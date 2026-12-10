//! Real RTX 5060 Ti validation for all 8 `KvCacheStorage` profiles
//! (`BFloat16`, `Int8Group64`, `Fp8E4M3Row256`, `Nvfp4Group16`,
//! `Fp8KeyNvfp4Value`, `Vq2`, `Q4KeyVq2Value`, `Bf16Packed`):
//! multi-page `kv_cache_append_quant` + `paged_softmax_attention_quant` vs FP64 CPU oracle.

use half::bf16;
use infernix_core::cuda::{CudaContext, CudaStream, DeviceBuffer};
use infernix_core::dtype::dtype_size;
use infernix_core::kv_format::{KvCacheStorage, paged_kv_storage_layout};
use infernix_ops::kernel_cache::KernelCache;
use infernix_ops::kv_quant::{PagedKvPlanes, kv_cache_append_quant, paged_softmax_attention_quant};

fn upload_bf16(ctx: &CudaContext, vals: &[f32]) -> (DeviceBuffer, Vec<f64>) {
    let bits: Vec<u16> = vals.iter().map(|&v| bf16::from_f32(v).to_bits()).collect();
    let raw: Vec<u8> = bits.iter().flat_map(|b| b.to_le_bytes()).collect();
    let f64s: Vec<f64> = bits
        .iter()
        .map(|&b| f64::from(bf16::from_bits(b).to_f32()))
        .collect();
    let mut buf = DeviceBuffer::alloc(ctx, raw.len()).unwrap();
    buf.copy_from_host(&raw).unwrap();
    ctx.synchronize().unwrap();
    (buf, f64s)
}

fn upload_f32(ctx: &CudaContext, vals: &[f32]) -> (DeviceBuffer, Vec<f64>) {
    let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let f64s: Vec<f64> = vals.iter().map(|&v| f64::from(v)).collect();
    let mut buf = DeviceBuffer::alloc(ctx, raw.len()).unwrap();
    buf.copy_from_host(&raw).unwrap();
    ctx.synchronize().unwrap();
    (buf, f64s)
}

fn upload_i32(ctx: &CudaContext, vals: &[i32]) -> DeviceBuffer {
    let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut buf = DeviceBuffer::alloc(ctx, raw.len()).unwrap();
    buf.copy_from_host(&raw).unwrap();
    ctx.synchronize().unwrap();
    buf
}

fn download_bf16(buf: &DeviceBuffer, n: usize) -> (Vec<u16>, Vec<f64>) {
    let mut raw = vec![0u8; n * 2];
    buf.copy_to_host(&mut raw).unwrap();
    let bits: Vec<u16> = raw
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect();
    let vals = bits
        .iter()
        .map(|&b| f64::from(bf16::from_bits(b).to_f32()))
        .collect();
    (bits, vals)
}

#[allow(clippy::too_many_arguments)]
fn cpu_causal_gqa_oracle(
    q: &[f64],
    k: &[f64],
    v: &[f64],
    sink: &[f64],
    q_tokens: usize,
    past_len: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    scale: f64,
    sliding_window: usize,
) -> Vec<f64> {
    let mut out = vec![0.0f64; q_tokens * n_heads * head_dim];
    let gqa = n_heads / n_kv_heads;
    for qt in 0..q_tokens {
        let q_pos = past_len + qt;
        let kv_begin = if sliding_window > 0 && q_pos + 1 > sliding_window {
            q_pos + 1 - sliding_window
        } else {
            0
        };
        let kv_end = q_pos + 1;
        for qh in 0..n_heads {
            let kvh = qh / gqa;
            let qv = &q[(qt * n_heads + qh) * head_dim..][..head_dim];
            let mut max_s = sink[qh];
            let mut scores = Vec::with_capacity(kv_end - kv_begin);
            for kp in kv_begin..kv_end {
                let kv = &k[(kp * n_kv_heads + kvh) * head_dim..][..head_dim];
                let dot: f64 = qv.iter().zip(kv.iter()).map(|(a, b)| a * b).sum();
                let s = dot * scale;
                max_s = max_s.max(s);
                scores.push(s);
            }
            let mut sum_w = (sink[qh] - max_s).exp();
            let mut acc = vec![0.0f64; head_dim];
            for (idx, kp) in (kv_begin..kv_end).enumerate() {
                let w = (scores[idx] - max_s).exp();
                sum_w += w;
                let vv = &v[(kp * n_kv_heads + kvh) * head_dim..][..head_dim];
                for d in 0..head_dim {
                    acc[d] += w * vv[d];
                }
            }
            let out_slice = &mut out[(qt * n_heads + qh) * head_dim..][..head_dim];
            for d in 0..head_dim {
                out_slice[d] = acc[d] / sum_w;
            }
        }
    }
    out
}

#[test]
fn gpu_kv_quant_all_8_profiles_append_and_paged_attention_vs_f64_oracle() {
    let ctx = CudaContext::new(0).unwrap();
    let stream = CudaStream::new(&ctx).unwrap();
    let cache = KernelCache::new();

    let n_heads = 4usize;
    let n_kv_heads = 2usize;
    let head_dim = 256usize;
    let num_pages = 3usize;
    let page_table = upload_i32(&ctx, &[2, 0, 1]);

    // Total sequence length = 70 tokens (crosses page boundary 64 -> 2 physical pages)
    let past_len = 67usize;
    let q_tokens = 3usize;
    let total_kv = past_len + q_tokens;
    let sliding_window = 48usize;
    let scale = 1.0f32 / (head_dim as f32).sqrt();

    let k_src: Vec<f32> = (0..total_kv * n_kv_heads * head_dim)
        .map(|i| (((i * 13) % 41) as f32 - 20.0) * 0.05)
        .collect();
    let v_src: Vec<f32> = (0..total_kv * n_kv_heads * head_dim)
        .map(|i| (((i * 19 + 7) % 37) as f32 - 18.0) * 0.05)
        .collect();
    let q_src: Vec<f32> = (0..q_tokens * n_heads * head_dim)
        .map(|i| (((i * 11 + 3) % 29) as f32 - 14.0) * 0.06)
        .collect();
    let sink_src = vec![0.1f32, -0.2, 0.3, -0.4];

    let (dk_pre, k_f64) = upload_bf16(&ctx, &k_src);
    let (dv_pre, v_f64) = upload_bf16(&ctx, &v_src);
    let (dq, q_f64) = upload_bf16(&ctx, &q_src);
    let (dsink, sink_f64) = upload_f32(&ctx, &sink_src);

    // Split append into 67 prefill + 3 decode tokens to test non-zero start_pos
    let dk_dec = DeviceBuffer::alloc(&ctx, q_tokens * n_kv_heads * head_dim * 2).unwrap();
    let dv_dec = DeviceBuffer::alloc(&ctx, q_tokens * n_kv_heads * head_dim * 2).unwrap();
    let k_dec_raw: Vec<u8> = k_src[past_len * n_kv_heads * head_dim..]
        .iter()
        .flat_map(|&v| bf16::from_f32(v).to_bits().to_le_bytes())
        .collect();
    let v_dec_raw: Vec<u8> = v_src[past_len * n_kv_heads * head_dim..]
        .iter()
        .flat_map(|&v| bf16::from_f32(v).to_bits().to_le_bytes())
        .collect();
    let mut dk_dec = dk_dec;
    let mut dv_dec = dv_dec;
    dk_dec.copy_from_host(&k_dec_raw).unwrap();
    dv_dec.copy_from_host(&v_dec_raw).unwrap();
    ctx.synchronize().unwrap();

    let oracle = cpu_causal_gqa_oracle(
        &q_f64,
        &k_f64,
        &v_f64,
        &sink_f64,
        q_tokens,
        past_len,
        n_heads,
        n_kv_heads,
        head_dim,
        f64::from(scale),
        sliding_window,
    );

    let all_profiles = [
        (KvCacheStorage::BFloat16, 0.015f64),
        (KvCacheStorage::Int8Group64, 0.025f64),
        (KvCacheStorage::Fp8E4M3Row256, 0.06f64),
        (KvCacheStorage::Nvfp4Group16, 0.22f64),
        (KvCacheStorage::Fp8KeyNvfp4Value, 0.22f64),
        (KvCacheStorage::Vq2, 0.35f64),
        (KvCacheStorage::Q4KeyVq2Value, 0.35f64),
        (KvCacheStorage::Bf16Packed, 0.015f64),
    ];

    let mut bf16_bits: Option<Vec<u16>> = None;
    let mut bf16p_bits: Option<Vec<u16>> = None;

    for &(storage, max_tol) in &all_profiles {
        let layout = paged_kv_storage_layout(storage, head_dim as i32).unwrap();
        let slots_total = num_pages * n_kv_heads * 64;

        let mut k_data = DeviceBuffer::alloc(
            &ctx,
            slots_total
                * (layout.key.data_leading_extent as usize)
                * dtype_size(layout.key.data_dtype),
        )
        .unwrap();
        let mut v_data = DeviceBuffer::alloc(
            &ctx,
            slots_total
                * (layout.value.data_leading_extent as usize)
                * dtype_size(layout.value.data_dtype),
        )
        .unwrap();
        k_data.memset_zero().unwrap();
        v_data.memset_zero().unwrap();

        let k_scale_buf = if layout.key.has_scale() {
            let mut b = DeviceBuffer::alloc(
                &ctx,
                slots_total
                    * (layout.key.scale_leading_extent as usize)
                    * dtype_size(layout.key.scale_dtype),
            )
            .unwrap();
            b.memset_zero().unwrap();
            Some(b)
        } else {
            None
        };
        let v_scale_buf = if layout.value.has_scale() {
            let mut b = DeviceBuffer::alloc(
                &ctx,
                slots_total
                    * (layout.value.scale_leading_extent as usize)
                    * dtype_size(layout.value.scale_dtype),
            )
            .unwrap();
            b.memset_zero().unwrap();
            Some(b)
        } else {
            None
        };

        let planes = PagedKvPlanes {
            k_data: k_data.as_device_ptr(),
            v_data: v_data.as_device_ptr(),
            k_scale: k_scale_buf.as_ref().map_or(0, |b| b.as_device_ptr()),
            v_scale: v_scale_buf.as_ref().map_or(0, |b| b.as_device_ptr()),
        };

        kv_cache_append_quant(
            &cache,
            &ctx,
            &stream,
            storage,
            dk_pre.as_device_ptr(),
            dv_pre.as_device_ptr(),
            planes,
            page_table.as_device_ptr(),
            0,
            past_len,
            n_kv_heads,
            head_dim,
        )
        .unwrap();

        kv_cache_append_quant(
            &cache,
            &ctx,
            &stream,
            storage,
            dk_dec.as_device_ptr(),
            dv_dec.as_device_ptr(),
            planes,
            page_table.as_device_ptr(),
            past_len,
            q_tokens,
            n_kv_heads,
            head_dim,
        )
        .unwrap();

        let dout = DeviceBuffer::alloc(&ctx, q_tokens * n_heads * head_dim * 2).unwrap();
        paged_softmax_attention_quant(
            &cache,
            &ctx,
            &stream,
            storage,
            dq.as_device_ptr(),
            planes,
            page_table.as_device_ptr(),
            dout.as_device_ptr(),
            q_tokens,
            past_len,
            n_heads,
            n_kv_heads,
            head_dim,
            scale,
            sliding_window,
            Some(dsink.as_device_ptr()),
        )
        .unwrap();
        stream.synchronize().unwrap();

        let (bits, got) = download_bf16(&dout, q_tokens * n_heads * head_dim);
        let mut max_abs = 0.0f64;
        let mut sq_err = 0.0f64;
        for (g, o) in got.iter().zip(oracle.iter()) {
            let e = (g - o).abs();
            max_abs = max_abs.max(e);
            sq_err += e * e;
        }
        let rmse = (sq_err / got.len() as f64).sqrt();
        println!(
            "KV {storage:?} ({}): max_abs={max_abs:.4e} rmse={rmse:.4e} (limit={max_tol})",
            storage.cli_name()
        );
        assert!(
            max_abs <= max_tol,
            "KV {storage:?} max_abs={max_abs} > {max_tol}"
        );

        if storage == KvCacheStorage::BFloat16 {
            bf16_bits = Some(bits);
        } else if storage == KvCacheStorage::Bf16Packed {
            bf16p_bits = Some(bits);
        }
    }

    assert_eq!(
        bf16_bits.unwrap(),
        bf16p_bits.unwrap(),
        "Bf16Packed must be bit-identical to BFloat16"
    );
}

#[test]
fn gpu_kv_bf16_packed_wide_exponents_and_escapes_match_bf16_bits() {
    let ctx = CudaContext::new(0).unwrap();
    let stream = CudaStream::new(&ctx).unwrap();
    let cache = KernelCache::new();

    let n_heads = 2usize;
    let n_kv_heads = 1usize;
    let head_dim = 256usize;
    let q_tokens = 2usize;
    let past_len = 2usize;
    let total_kv = past_len + q_tokens;
    let page_table = upload_i32(&ctx, &[0]);

    // Mix normal exponents, zeros, and up to 4 wide-exponent escapes per 256-dim row.
    let mut k_src = vec![0.0f32; total_kv * n_kv_heads * head_dim];
    let mut v_src = vec![0.0f32; total_kv * n_kv_heads * head_dim];
    for t in 0..total_kv {
        for d in 0..head_dim {
            let idx = t * head_dim + d;
            k_src[idx] = match d {
                3 => 1e-18,
                47 => 1e12,
                129 => -2.5e-15,
                211 => 0.0,
                _ => ((d as f32 - 128.0) * 0.02) * ((t + 1) as f32),
            };
            v_src[idx] = match d {
                11 => 3.5e10,
                99 => 0.0,
                188 => -1.5e-14,
                _ => (((d * 7 + t) % 23) as f32 - 11.0) * 0.04,
            };
        }
    }
    let q_src: Vec<f32> = (0..q_tokens * n_heads * head_dim)
        .map(|i| (((i * 5) % 19) as f32 - 9.0) * 1e-13)
        .collect();
    let (dk, _) = upload_bf16(&ctx, &k_src);
    let (dv, _) = upload_bf16(&ctx, &v_src);
    let (dq, _) = upload_bf16(&ctx, &q_src);

    let mut bits_pair = Vec::new();
    for storage in [KvCacheStorage::BFloat16, KvCacheStorage::Bf16Packed] {
        let layout = paged_kv_storage_layout(storage, head_dim as i32).unwrap();
        let slots = 64usize;
        let mut kd = DeviceBuffer::alloc(
            &ctx,
            slots * layout.key.data_leading_extent as usize * dtype_size(layout.key.data_dtype),
        )
        .unwrap();
        let mut vd = DeviceBuffer::alloc(
            &ctx,
            slots * layout.value.data_leading_extent as usize * dtype_size(layout.value.data_dtype),
        )
        .unwrap();
        kd.memset_zero().unwrap();
        vd.memset_zero().unwrap();
        let ks = if layout.key.has_scale() {
            Some(
                DeviceBuffer::alloc(&ctx, slots * layout.key.scale_leading_extent as usize)
                    .unwrap(),
            )
        } else {
            None
        };
        let vs = if layout.value.has_scale() {
            Some(
                DeviceBuffer::alloc(&ctx, slots * layout.value.scale_leading_extent as usize)
                    .unwrap(),
            )
        } else {
            None
        };
        let planes = PagedKvPlanes {
            k_data: kd.as_device_ptr(),
            v_data: vd.as_device_ptr(),
            k_scale: ks.as_ref().map_or(0, |b| b.as_device_ptr()),
            v_scale: vs.as_ref().map_or(0, |b| b.as_device_ptr()),
        };
        kv_cache_append_quant(
            &cache,
            &ctx,
            &stream,
            storage,
            dk.as_device_ptr(),
            dv.as_device_ptr(),
            planes,
            page_table.as_device_ptr(),
            0,
            total_kv,
            n_kv_heads,
            head_dim,
        )
        .unwrap();
        let dout = DeviceBuffer::alloc(&ctx, q_tokens * n_heads * head_dim * 2).unwrap();
        paged_softmax_attention_quant(
            &cache,
            &ctx,
            &stream,
            storage,
            dq.as_device_ptr(),
            planes,
            page_table.as_device_ptr(),
            dout.as_device_ptr(),
            q_tokens,
            past_len,
            n_heads,
            n_kv_heads,
            head_dim,
            1.0 / 16.0,
            0,
            None,
        )
        .unwrap();
        stream.synchronize().unwrap();
        let (b, _) = download_bf16(&dout, q_tokens * n_heads * head_dim);
        bits_pair.push(b);
    }
    assert_eq!(
        bits_pair[0], bits_pair[1],
        "Bf16Packed with wide exponents/escapes/zeros must match BFloat16 bit-for-bit"
    );
}
