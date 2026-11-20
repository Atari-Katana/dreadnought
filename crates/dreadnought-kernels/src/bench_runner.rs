use crate::ops::fused_swiglu_f32;
use crate::transformer::TransformerArchConfig;
use dreadnought_autotune::{KernelBenchRunner, KernelTileConfig, TunableOpKind, TuningKey};
use half::f16;
use std::hint::black_box;
use std::time::Instant;
use tokio_util::sync::CancellationToken;

#[cfg(feature = "cuda")]
const AUTOTUNE_NVRTC_BENCH_SRC: &str = r#"
extern "C" __global__ void bench_splitk_paged_attn_f32(
    const float* __restrict__ q,
    const float* __restrict__ kv,
    float* __restrict__ partial_out,
    const int seq_len,
    const int head_dim)
{
    const int d = threadIdx.x;
    const int split_id = blockIdx.z;
    const int q_idx = blockIdx.x;
    if (d >= head_dim) return;

    const int chunk = (seq_len + SPLIT_K - 1) / SPLIT_K;
    const int start = split_id * chunk;
    int end = start + chunk;
    if (end > seq_len) end = seq_len;

    const float q_v = q[q_idx * head_dim + d];
    float m_i = -1e30f;
    float l_i = 0.0f;
    float acc = 0.0f;
    for (int tile_base = start; tile_base < end; tile_base += BLOCK_N) {
        int tile_end = tile_base + BLOCK_N;
        if (tile_end > end) tile_end = end;
        for (int pos = tile_base; pos < tile_end; ++pos) {
            const float k_v = kv[(pos * 2) * head_dim + d];
            const float v_v = kv[(pos * 2 + 1) * head_dim + d];
            const float score = q_v * k_v * 0.0883883f;
            const float m_new = fmaxf(m_i, score);
            const float alpha = expf(m_i - m_new);
            const float p = expf(score - m_new);
            acc = acc * alpha + p * v_v;
            l_i = l_i * alpha + p;
            m_i = m_new;
        }
    }
    partial_out[(q_idx * SPLIT_K + split_id) * head_dim + d] = (l_i > 0.0f) ? (acc / l_i) : 0.0f;
}
"#;

/// Production Stage 3 `KernelBenchRunner` measuring real median microsecond latencies across
/// parameterized Split-K Paged/Tree Attention, Cache-Blocked Quantized GEMM, and Fused SwiGLU.
pub struct LiveKernelBenchRunner {
    arch: TransformerArchConfig,
    max_bench_seq_len: usize,
    max_bench_batch_tokens: usize,
    #[cfg(feature = "cuda")]
    cuda_dev: Option<std::sync::Arc<cudarc::driver::CudaDevice>>,
}

impl LiveKernelBenchRunner {
    pub fn new(arch: TransformerArchConfig) -> Self {
        Self {
            arch,
            max_bench_seq_len: 8192,
            max_bench_batch_tokens: 512,
            #[cfg(feature = "cuda")]
            cuda_dev: cudarc::driver::CudaDevice::new(0).ok(),
        }
    }

    pub fn with_scratch_caps(mut self, max_batch_tokens: usize, max_seq_len: usize) -> Self {
        self.max_bench_batch_tokens = max_batch_tokens.max(4);
        self.max_bench_seq_len = max_seq_len.max(64);
        self
    }

    /// Executes exact Split-K + `block_n`-tiled online-softmax Paged/Tree Attention on host/reference
    /// memory, merging `cand.split_k` partial `(m_s, l_s, o_s)` FlashAttention states via log-sum-exp.
    #[allow(clippy::too_many_arguments)]
    pub fn run_tiled_attention_once(
        &self,
        cand: &KernelTileConfig,
        q: &[f32],
        kv_flat: &[f32],
        anc_masks: Option<&[u64]>,
        batch_tokens: usize,
        seq_len: usize,
        out: &mut [f32],
    ) {
        let num_q_heads = self.arch.num_q_heads;
        let num_kv_heads = self.arch.num_kv_heads;
        let gqa_group = (num_q_heads / num_kv_heads).max(1);
        let d_dim = self.arch.head_dim;
        let sm_scale = 1.0f32 / (d_dim as f32).sqrt();
        let split_k = (cand.split_k.max(1) as usize).min(seq_len.max(1));
        let block_n = cand.block_n.max(16) as usize;
        let block_m = cand.block_m.max(1) as usize;
        let kv_stride = num_kv_heads * d_dim;
        let split_chunk = seq_len.div_ceil(split_k);

        let mut split_m = vec![f32::NEG_INFINITY; split_k];
        let mut split_l = vec![0.0f32; split_k];
        let mut split_o = vec![0.0f32; split_k * d_dim];

        for m_base in (0..batch_tokens).step_by(block_m) {
            let m_end = (m_base + block_m).min(batch_tokens);
            for tok_idx in m_base..m_end {
                let tree_mask = anc_masks.map(|m| m[tok_idx % m.len()]).unwrap_or(u64::MAX);
                for qh in 0..num_q_heads {
                    let kvh = qh / gqa_group;
                    let q_off = (tok_idx * num_q_heads + qh) * d_dim;
                    let q_vec = &q[q_off..q_off + d_dim];

                    for s in 0..split_k {
                        let s_start = s * split_chunk;
                        let s_end = (s_start + split_chunk).min(seq_len);
                        let mut m_i = f32::NEG_INFINITY;
                        let mut l_i = 0.0f32;
                        let o_slice = &mut split_o[s * d_dim..(s + 1) * d_dim];
                        o_slice.fill(0.0);

                        for n_base in (s_start..s_end).step_by(block_n) {
                            let n_end = (n_base + block_n).min(s_end);
                            for pos in n_base..n_end {
                                if anc_masks.is_some() && pos + 64 >= seq_len {
                                    let bit = (pos + 64) - seq_len;
                                    if bit < 64 && ((tree_mask >> bit) & 1) == 0 {
                                        continue;
                                    }
                                }
                                let k_off = (pos * 2) * kv_stride + kvh * d_dim;
                                let v_off = (pos * 2 + 1) * kv_stride + kvh * d_dim;
                                let mut dot = 0.0f32;
                                for d in 0..d_dim {
                                    dot += q_vec[d] * kv_flat[k_off + d];
                                }
                                let score = dot * sm_scale;
                                let m_new = m_i.max(score);
                                let alpha = (m_i - m_new).exp();
                                let p = (score - m_new).exp();
                                for d in 0..d_dim {
                                    o_slice[d] = o_slice[d] * alpha + p * kv_flat[v_off + d];
                                }
                                l_i = l_i * alpha + p;
                                m_i = m_new;
                            }
                        }
                        split_m[s] = m_i;
                        split_l[s] = l_i;
                    }

                    let global_m = split_m.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let out_slice = &mut out[q_off..q_off + d_dim];
                    out_slice.fill(0.0);
                    let mut global_l = 0.0f32;
                    if global_m.is_finite() {
                        for s in 0..split_k {
                            if split_l[s] <= 0.0 {
                                continue;
                            }
                            let scale = (split_m[s] - global_m).exp();
                            global_l += split_l[s] * scale;
                            let o_part = &split_o[s * d_dim..(s + 1) * d_dim];
                            for d in 0..d_dim {
                                out_slice[d] += o_part[d] * scale;
                            }
                        }
                        if global_l > 0.0 {
                            let inv_l = 1.0 / global_l;
                            for v in out_slice.iter_mut() {
                                *v *= inv_l;
                            }
                        }
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_tiled_q8_gemm_once(
        &self,
        cand: &KernelTileConfig,
        x: &[f32],
        w_q8: &[u8],
        m_rows: usize,
        n_cols: usize,
        k_inner: usize,
        out: &mut [f32],
    ) {
        out.fill(0.0);
        let bm = (cand.block_m.max(8) as usize).min(m_rows.max(1));
        let bn = (cand.block_n.max(16) as usize).min(n_cols.max(1));
        let bk = ((cand.block_k.max(32) as usize) / 32 * 32)
            .max(32)
            .min(k_inner.max(32));
        let blocks_per_row = k_inner / 32;
        let row_bytes = blocks_per_row * 34;

        for m0 in (0..m_rows).step_by(bm) {
            let m1 = (m0 + bm).min(m_rows);
            for n0 in (0..n_cols).step_by(bn) {
                let n1 = (n0 + bn).min(n_cols);
                for k0 in (0..k_inner).step_by(bk) {
                    let k1 = (k0 + bk).min(k_inner);
                    let blk_start = k0 / 32;
                    let blk_end = k1 / 32;
                    for m in m0..m1 {
                        let x_row = &x[m * k_inner..(m + 1) * k_inner];
                        let out_row = &mut out[m * n_cols..(m + 1) * n_cols];
                        for n in n0..n1 {
                            let w_row = &w_q8[n * row_bytes..(n + 1) * row_bytes];
                            let mut partial = 0.0f32;
                            for b in blk_start..blk_end {
                                let blk = &w_row[b * 34..(b + 1) * 34];
                                let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                                let x_seg = &x_row[b * 32..(b + 1) * 32];
                                let mut b_sum = 0.0f32;
                                for i in 0..32 {
                                    b_sum += ((blk[2 + i] as i8) as f32) * x_seg[i];
                                }
                                partial += d * b_sum;
                            }
                            out_row[n] += partial;
                        }
                    }
                }
            }
        }
    }

    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    fn try_benchmark_cuda_attention(
        &self,
        dev: &std::sync::Arc<cudarc::driver::CudaDevice>,
        cand: &KernelTileConfig,
        batch_tokens: usize,
        seq_len: usize,
        warmup_iters: usize,
        timed_iters: usize,
        cancel: &CancellationToken,
    ) -> Option<f64> {
        use cudarc::driver::{LaunchAsync, LaunchConfig};
        use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions};

        let d_dim = self.arch.head_dim;
        if d_dim > 256 {
            return None;
        }
        let split_k = cand.split_k.max(1);
        let opts = CompileOptions {
            options: vec![
                format!("-DBLOCK_N={}", cand.block_n.max(16)),
                format!("-DSPLIT_K={split_k}"),
                "--use_fast_math".to_string(),
            ],
            ..Default::default()
        };
        let ptx = compile_ptx_with_opts(AUTOTUNE_NVRTC_BENCH_SRC, opts).ok()?;
        let mod_name: &'static str = Box::leak(
            format!("dn_bench_{}_{}_{}", cand.block_n, cand.num_warps, split_k).into_boxed_str(),
        );
        dev.load_ptx(ptx, mod_name, &["bench_splitk_paged_attn_f32"])
            .ok()?;

        let q_dev = dev.alloc_zeros::<f32>(batch_tokens * d_dim).ok()?;
        let kv_dev = dev.alloc_zeros::<f32>(seq_len * 2 * d_dim).ok()?;
        let mut out_dev = dev
            .alloc_zeros::<f32>(batch_tokens * (split_k as usize) * d_dim)
            .ok()?;

        let cfg = LaunchConfig {
            grid_dim: (batch_tokens as u32, 1, split_k),
            block_dim: (d_dim as u32, 1, 1),
            shared_mem_bytes: 0,
        };

        for _ in 0..warmup_iters {
            if cancel.is_cancelled() {
                return None;
            }
            let f = dev.get_func(mod_name, "bench_splitk_paged_attn_f32")?;
            unsafe {
                f.launch(cfg, (&q_dev, &kv_dev, &mut out_dev, seq_len as i32, d_dim as i32))
                    .ok()?;
            }
        }
        dev.synchronize().ok()?;

        let mut samples_us = Vec::with_capacity(timed_iters);
        for _ in 0..timed_iters {
            if cancel.is_cancelled() {
                return None;
            }
            let start_ev = cudarc::driver::result::event::create(
                cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT,
            )
            .ok()?;
            let stop_ev = cudarc::driver::result::event::create(
                cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT,
            )
            .ok()?;
            let f = dev.get_func(mod_name, "bench_splitk_paged_attn_f32")?;
            unsafe {
                cudarc::driver::result::event::record(start_ev, *dev.cu_stream()).ok()?;
                f.launch(cfg, (&q_dev, &kv_dev, &mut out_dev, seq_len as i32, d_dim as i32))
                    .ok()?;
                cudarc::driver::result::event::record(stop_ev, *dev.cu_stream()).ok()?;
                cudarc::driver::result::stream::synchronize(*dev.cu_stream()).ok()?;
                let ms = cudarc::driver::result::event::elapsed(start_ev, stop_ev).ok()?;
                let _ = cudarc::driver::result::event::destroy(start_ev);
                let _ = cudarc::driver::result::event::destroy(stop_ev);
                samples_us.push((ms as f64) * 1000.0);
            }
        }
        Some(median_f64(&mut samples_us))
    }
}

impl KernelBenchRunner for LiveKernelBenchRunner {
    fn benchmark_tile(
        &self,
        key: &TuningKey,
        cand: &KernelTileConfig,
        warmup_iters: usize,
        timed_iters: usize,
        cancel: &CancellationToken,
    ) -> Result<(f64, f64), &'static str> {
        if cancel.is_cancelled() {
            return Err("preempted");
        }
        if cand.block_m == 0 || cand.block_n == 0 || cand.num_warps == 0 {
            return Err("zero tile dimension");
        }
        let timed_runs = timed_iters.max(1);
        let batch_tokens = (key.batch_bucket as usize).clamp(1, self.max_bench_batch_tokens);
        let seq_len = (key.seq_len_bucket as usize).clamp(32, self.max_bench_seq_len);

        match key.op {
            TunableOpKind::PagedDecodeAttention | TunableOpKind::SpeculativeTreeAttention => {
                #[cfg(feature = "cuda")]
                if let Some(ref dev) = self.cuda_dev {
                    if let Some(cuda_med_us) = self.try_benchmark_cuda_attention(
                        dev,
                        cand,
                        batch_tokens,
                        seq_len,
                        warmup_iters,
                        timed_runs,
                        cancel,
                    ) {
                        let kv_bytes = (seq_len
                            * 2
                            * self.arch.num_kv_heads
                            * self.arch.head_dim
                            * key.dtype.element_size_bytes())
                            as f64;
                        let gbps = (kv_bytes / (cuda_med_us * 1e-6)) / 1e9;
                        return Ok((cuda_med_us.max(0.05), gbps));
                    }
                }

                let h_dim = self.arch.hidden_size;
                let kv_dim = self.arch.num_kv_heads * self.arch.head_dim;
                let q: Vec<f32> = (0..(batch_tokens * h_dim))
                    .map(|i| ((i * 13 % 29) as f32 - 14.0) * 0.05)
                    .collect();
                let kv_flat: Vec<f32> = (0..(seq_len * 2 * kv_dim))
                    .map(|i| ((i * 7 % 23) as f32 - 11.0) * 0.05)
                    .collect();
                let tree_masks: Option<Vec<u64>> =
                    if key.op == TunableOpKind::SpeculativeTreeAttention {
                        Some(
                            (0..batch_tokens)
                                .map(|i| (1u64 << ((i % 16) + 1)) - 1)
                                .collect(),
                        )
                    } else {
                        None
                    };
                let mut out = vec![0.0f32; batch_tokens * h_dim];

                for _ in 0..warmup_iters {
                    if cancel.is_cancelled() {
                        return Err("preempted");
                    }
                    self.run_tiled_attention_once(
                        cand,
                        black_box(&q),
                        black_box(&kv_flat),
                        tree_masks.as_deref(),
                        batch_tokens,
                        seq_len,
                        black_box(&mut out),
                    );
                }

                let mut latencies_us = Vec::with_capacity(timed_runs);
                for _ in 0..timed_runs {
                    if cancel.is_cancelled() {
                        return Err("preempted");
                    }
                    let t0 = Instant::now();
                    self.run_tiled_attention_once(
                        cand,
                        black_box(&q),
                        black_box(&kv_flat),
                        tree_masks.as_deref(),
                        batch_tokens,
                        seq_len,
                        black_box(&mut out),
                    );
                    black_box(&out);
                    latencies_us.push(t0.elapsed().as_secs_f64() * 1_000_000.0);
                }

                let med_us = median_f64(&mut latencies_us).max(0.05);
                let total_bytes = ((batch_tokens * h_dim + seq_len * 2 * kv_dim) * 4) as f64;
                let gbps = (total_bytes / (med_us * 1e-6)) / 1e9;
                Ok((med_us, gbps))
            }
            TunableOpKind::RaggedPrefillGemm => {
                let k_inner = self.arch.hidden_size.div_ceil(32) * 32;
                let n_cols = self.arch.hidden_size.max(32);
                let x: Vec<f32> = (0..(batch_tokens * k_inner))
                    .map(|i| ((i % 19) as f32 - 9.0) * 0.04)
                    .collect();
                let num_blocks = n_cols * (k_inner / 32);
                let mut w_q8 = Vec::with_capacity(num_blocks * 34);
                let scale_bytes = f16::from_f32(0.02).to_le_bytes();
                for b in 0..num_blocks {
                    w_q8.extend_from_slice(&scale_bytes);
                    for i in 0..32 {
                        w_q8.push(((((b + i) % 15) as i8) - 7) as u8);
                    }
                }
                let mut out = vec![0.0f32; batch_tokens * n_cols];

                for _ in 0..warmup_iters {
                    if cancel.is_cancelled() {
                        return Err("preempted");
                    }
                    self.run_tiled_q8_gemm_once(
                        cand,
                        black_box(&x),
                        black_box(&w_q8),
                        batch_tokens,
                        n_cols,
                        k_inner,
                        black_box(&mut out),
                    );
                }

                let mut latencies_us = Vec::with_capacity(timed_runs);
                for _ in 0..timed_runs {
                    if cancel.is_cancelled() {
                        return Err("preempted");
                    }
                    let t0 = Instant::now();
                    self.run_tiled_q8_gemm_once(
                        cand,
                        black_box(&x),
                        black_box(&w_q8),
                        batch_tokens,
                        n_cols,
                        k_inner,
                        black_box(&mut out),
                    );
                    black_box(&out);
                    latencies_us.push(t0.elapsed().as_secs_f64() * 1_000_000.0);
                }

                let med_us = median_f64(&mut latencies_us).max(0.05);
                let flops = (2 * batch_tokens * n_cols * k_inner) as f64;
                let gflops = (flops / (med_us * 1e-6)) / 1e9;
                Ok((med_us, gflops))
            }
            TunableOpKind::FusedSwiGluMlp => {
                let inter = self.arch.intermediate_size.max(64);
                let total_elems = batch_tokens * inter;
                let tile_elems = ((cand.block_m * cand.block_n) as usize).clamp(64, total_elems);
                let gate: Vec<f32> = (0..total_elems)
                    .map(|i| ((i % 23) as f32 - 11.0) * 0.1)
                    .collect();
                let up: Vec<f32> = (0..total_elems)
                    .map(|i| ((i % 17) as f32 - 8.0) * 0.1)
                    .collect();
                let mut out = vec![0.0f32; total_elems];

                let run_chunked = |out_buf: &mut [f32]| -> Result<(), &'static str> {
                    for start in (0..total_elems).step_by(tile_elems) {
                        let end = (start + tile_elems).min(total_elems);
                        fused_swiglu_f32(
                            &gate[start..end],
                            &up[start..end],
                            &mut out_buf[start..end],
                        )
                        .map_err(|_| "SwiGLU tile error")?;
                    }
                    Ok(())
                };

                for _ in 0..warmup_iters {
                    if cancel.is_cancelled() {
                        return Err("preempted");
                    }
                    run_chunked(black_box(&mut out))?;
                }

                let mut latencies_us = Vec::with_capacity(timed_runs);
                for _ in 0..timed_runs {
                    if cancel.is_cancelled() {
                        return Err("preempted");
                    }
                    let t0 = Instant::now();
                    run_chunked(black_box(&mut out))?;
                    black_box(&out);
                    latencies_us.push(t0.elapsed().as_secs_f64() * 1_000_000.0);
                }

                let med_us = median_f64(&mut latencies_us).max(0.05);
                let bytes_moved = (total_elems * 3 * 4) as f64;
                let gbps = (bytes_moved / (med_us * 1e-6)) / 1e9;
                Ok((med_us, gbps))
            }
        }
    }
}

fn median_f64(samples: &mut [f64]) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    samples.sort_by(|a, b| a.total_cmp(b));
    let mid = samples.len() / 2;
    if samples.len() % 2 == 1 {
        samples[mid]
    } else {
        0.5 * (samples[mid - 1] + samples[mid])
    }
}
