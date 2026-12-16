//! GPU bandwidth + `infernix_ops::linear` matmul microbenchmark and reproducible generation digest.

use std::path::Path;

use half::bf16;
use infernix_core::cuda::{CudaContext, CudaEvent, CudaStream, DeviceBuffer, inspect_device};
use infernix_core::weight::{QType, QuantLayout, weight_geometry};
use infernix_ops::kernel_cache::KernelCache;
use infernix_ops::linear::{LinearOutDType, linear};
use infernix_runtime::engine::Engine;
use infernix_runtime::sampling::resolve_sampling;
use infernix_runtime::types::{
    EngineOptions, GenerationRequest, KvCapacityPolicy, LogitsDtype, ModelSamplingDefaults,
    ReasoningBan, SamplingMode, SamplingOverrides, StopPolicy,
};
use sha2::{Digest, Sha256};

#[allow(clippy::too_many_arguments)]
pub fn cmd_bench_gpu(
    device: i32,
    m: usize,
    n: usize,
    k: usize,
    iters: usize,
) -> Result<(), String> {
    if m == 0 || n == 0 || k == 0 || iters == 0 {
        return Err("bench-gpu requires positive --m, --n, --k, and --iters".into());
    }
    let info = inspect_device(device).map_err(|e| e.to_string())?;
    let ctx = CudaContext::new(device).map_err(|e| e.to_string())?;
    let stream = CudaStream::new(&ctx).map_err(|e| e.to_string())?;
    let cache = KernelCache::new();
    let ev_start = CudaEvent::new(&ctx, true).map_err(|e| e.to_string())?;
    let ev_stop = CudaEvent::new(&ctx, true).map_err(|e| e.to_string())?;

    let tools_cfg = &infernix_core::tuning::active_tuning().tools;
    // 1. Device-to-Device HBM copy benchmark
    let copy_bytes: usize = tools_cfg.bench_gpu_copy_bytes.max(4096) as usize;
    let warmup = tools_cfg.bench_gpu_warmup_iters as usize;
    let mut src = DeviceBuffer::alloc(&ctx, copy_bytes).map_err(|e| e.to_string())?;
    let mut dst = DeviceBuffer::alloc(&ctx, copy_bytes).map_err(|e| e.to_string())?;
    src.memset_zero_async(&stream).map_err(|e| e.to_string())?;
    for _ in 0..warmup {
        dst.copy_from_device_async(&src, copy_bytes, &stream)
            .map_err(|e| e.to_string())?;
    }
    stream.synchronize().map_err(|e| e.to_string())?;

    ev_start.record(&stream).map_err(|e| e.to_string())?;
    for _ in 0..iters {
        dst.copy_from_device_async(&src, copy_bytes, &stream)
            .map_err(|e| e.to_string())?;
    }
    ev_stop.record(&stream).map_err(|e| e.to_string())?;
    ev_stop.synchronize().map_err(|e| e.to_string())?;
    let d2d_ms = f64::from(ev_stop.elapsed_ms(&ev_start).map_err(|e| e.to_string())?);
    let d2d_gb_s = if d2d_ms > 0.0 {
        // 2x bytes moved (read + write)
        ((2.0 * (copy_bytes as f64) * (iters as f64)) / 1e9) / (d2d_ms / 1e3)
    } else {
        0.0
    };
    drop(src);
    drop(dst);

    // 2. BF16 Linear matmul benchmark: Y[M, N] = X[M, K] @ W[N, K]^T
    let x_host: Vec<u8> = (0..(m * k))
        .flat_map(|i| {
            bf16::from_f32(((i % 13) as f32 - 6.0) * 0.05)
                .to_bits()
                .to_le_bytes()
        })
        .collect();
    let w_host: Vec<u8> = (0..(n * k))
        .flat_map(|i| {
            bf16::from_f32(((i % 17) as f32 - 8.0) * 0.03)
                .to_bits()
                .to_le_bytes()
        })
        .collect();
    let mut d_x = DeviceBuffer::alloc(&ctx, x_host.len()).map_err(|e| e.to_string())?;
    let mut d_w = DeviceBuffer::alloc(&ctx, w_host.len()).map_err(|e| e.to_string())?;
    let d_y = DeviceBuffer::alloc(&ctx, m * n * 2).map_err(|e| e.to_string())?;
    d_x.copy_from_host(&x_host).map_err(|e| e.to_string())?;
    d_w.copy_from_host(&w_host).map_err(|e| e.to_string())?;
    let geom = weight_geometry(QType::Bf16, QuantLayout::Contiguous, &[n as u64, k as u64])
        .map_err(|e| e.to_string())?;

    // Warmup
    linear(
        &cache,
        &ctx,
        &stream,
        d_x.as_device_ptr(),
        d_w.as_device_ptr(),
        &geom,
        m,
        d_y.as_device_ptr(),
        LinearOutDType::Bf16,
    )
    .map_err(|e| e.to_string())?;
    stream.synchronize().map_err(|e| e.to_string())?;

    ev_start.record(&stream).map_err(|e| e.to_string())?;
    for _ in 0..iters {
        linear(
            &cache,
            &ctx,
            &stream,
            d_x.as_device_ptr(),
            d_w.as_device_ptr(),
            &geom,
            m,
            d_y.as_device_ptr(),
            LinearOutDType::Bf16,
        )
        .map_err(|e| e.to_string())?;
    }
    ev_stop.record(&stream).map_err(|e| e.to_string())?;
    ev_stop.synchronize().map_err(|e| e.to_string())?;
    let mm_ms = f64::from(ev_stop.elapsed_ms(&ev_start).map_err(|e| e.to_string())?);
    let per_iter_ms = mm_ms / (iters as f64);
    let flops = 2.0 * (m as f64) * (n as f64) * (k as f64);
    let tflops = (flops / 1e12) / (per_iter_ms / 1e3);
    let bytes_moved = ((m * k + n * k + m * n) * 2) as f64;
    let mm_gb_s = (bytes_moved / 1e9) / (per_iter_ms / 1e3);

    println!(
        "gpu={} sm={}.{} iters={iters}",
        info.name, info.cc_major, info.cc_minor
    );
    println!("  d2d_copy_64mib: total_ms={d2d_ms:.3} eff_bw={d2d_gb_s:.2} GB/s");
    println!(
        "  bf16_linear ({m}x{k} @ {n}x{k}^T): per_iter_ms={per_iter_ms:.4} eff_tflops={tflops:.4} eff_bw={mm_gb_s:.2} GB/s"
    );
    Ok(())
}

pub fn cmd_digest(artifact: &Path, prompt: &str, max_new: u32, device: i32) -> Result<(), String> {
    let opts = EngineOptions {
        artifact_path: artifact.to_path_buf(),
        device_ordinal: device,
        kv_capacity: KvCapacityPolicy::explicit_capacity(256),
        max_context_tokens: Some(256),
        reproducible: true,
        logits_dtype: LogitsDtype::Fp32,
        ..EngineOptions::default()
    };
    let engine = Engine::start(opts).map_err(|e| format!("Engine::start failed: {e}"))?;
    let vocab = engine.metadata().vocab_size.max(32) as i32;
    let mut prompt_tokens: Vec<i32> = prompt.bytes().map(|b| i32::from(b) % vocab).collect();
    if prompt_tokens.is_empty() {
        prompt_tokens.push(0);
    }

    let sampling = resolve_sampling(
        ModelSamplingDefaults::default(),
        SamplingMode::Default,
        SamplingOverrides {
            temperature: Some(0.0),
            seed: Some(0),
            ..SamplingOverrides::default()
        },
        false,
        false,
        LogitsDtype::Fp32,
    )
    .map_err(|e| e.to_string())?;

    let req = GenerationRequest {
        prompt_tokens,
        max_tokens: max_new,
        sampling,
        stop: StopPolicy::default(),
        decision: false,
        allow_prefix_reuse: false,
        apply_ablate: None,
        tokenizer: None,
        compiled_grammar: None,
        reasoning_ban: ReasoningBan::inactive(),
        beacon_ratio: None,
        kv_sink_tokens: None,
        kv_window_tokens: None,
    };
    let res = engine.generate(req).map_err(|e| e.to_string())?;
    let mut hasher = Sha256::new();
    for t in &res.tokens {
        hasher.update(t.to_le_bytes());
    }
    let digest = hex::encode(hasher.finalize());
    println!(
        "tokens={:?} completion={} sha256={digest}",
        res.tokens, res.completion_tokens
    );
    engine.shutdown();
    Ok(())
}
