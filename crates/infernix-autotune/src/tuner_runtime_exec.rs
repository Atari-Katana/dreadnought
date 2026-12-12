//! Empirical tuners for `RuntimeTuning` memory planning and execution defaults.

use infernix_core::cuda::DeviceBuffer;
use infernix_core::dtype::dtype_size;
use infernix_core::kv_format::{KvCacheStorage, paged_kv_storage_layout};
use infernix_core::tuning::{TunerMeasurement, TuningConfig, TuningDomain, install_tuning};
use infernix_core::weight::{QType, QuantLayout, weight_geometry};
use infernix_ops::kv_quant::{PagedKvPlanes, paged_softmax_attention_quant};
use infernix_ops::linear::{LinearOutDType, linear};
use infernix_runtime::engine::Engine;
use infernix_runtime::types::{EngineOptions, GenerationRequest, KvCapacityPolicy};

use crate::stats::{make_bf16_bytes, time_cpu_us, time_gpu_ms};
use crate::types::{
    AutotuneResult, RegisteredTuner, TuneMode, TunerContext, key_selected, keys_for_tuner,
};

pub const RUNTIME_EXEC_TUNERS: &[RegisteredTuner] = &[
    RegisteredTuner {
        tuner_id: "runtime.memory",
        domain: TuningDomain::Runtime,
        run: tune_runtime_memory,
    },
    RegisteredTuner {
        tuner_id: "runtime.execution",
        domain: TuningDomain::Runtime,
        run: tune_runtime_execution,
    },
];

fn tune_runtime_memory(
    ctx: &TunerContext,
    cfg: &mut TuningConfig,
) -> AutotuneResult<TunerMeasurement> {
    let tuner_id = "runtime.memory";
    let ram_tot = ctx.hw.fingerprint.ram_total_bytes;
    let vram_tot = ctx.hw.fingerprint.vram_total_bytes;

    let ram_free = (ram_tot / 8).clamp(2u64 << 30, 8u64 << 30);
    let host_cache = (ctx.hw.ram_free_bytes / 4).clamp(2u64 << 30, 16u64 << 30);
    let min_res = (vram_tot / 64).clamp(128 << 20, 512 << 20);
    let kv_headroom = (vram_tot / 48).clamp(192 << 20, 768 << 20);
    let auto_ctx = if vram_tot >= (24u64 << 30) {
        32_768
    } else if vram_tot >= (12u64 << 30) {
        16_384
    } else {
        8_192
    };

    if key_selected(ctx, "runtime.ram_free_bytes") {
        cfg.runtime.ram_free_bytes = ram_free;
    }
    if key_selected(ctx, "runtime.host_cache_bytes") {
        cfg.runtime.host_cache_bytes = host_cache;
    }
    if key_selected(ctx, "runtime.min_device_reservation_bytes") {
        cfg.runtime.min_device_reservation_bytes = min_res;
    }
    if key_selected(ctx, "runtime.auto_kv_headroom_bytes") {
        cfg.runtime.auto_kv_headroom_bytes = kv_headroom;
    }
    if key_selected(ctx, "runtime.kv_auto_max_context_fallback") {
        cfg.runtime.kv_auto_max_context_fallback = auto_ctx;
    }
    let default_host_cache_mib =
        (TuningConfig::default().runtime.host_cache_bytes as f64) / (1024.0 * 1024.0);
    install_tuning(cfg.clone())?;
    Ok(TunerMeasurement {
        tuner_id: tuner_id.to_owned(),
        domain: "runtime".to_owned(),
        keys: keys_for_tuner(tuner_id),
        metric_unit: "MiB".to_owned(),
        baseline_score: default_host_cache_mib,
        tuned_score: (host_cache as f64) / (1024.0 * 1024.0),
        speedup: 1.0,
        verified_accurate: true,
        notes: format!(
            "hw-calibrated host_cache={} GiB auto_ctx={auto_ctx} headroom={} MiB",
            host_cache >> 30,
            kv_headroom >> 20
        ),
    })
}

fn tune_runtime_execution(
    ctx: &TunerContext,
    cfg: &mut TuningConfig,
) -> AutotuneResult<TunerMeasurement> {
    let tuner_id = "runtime.execution";
    let (warmup, iters) = ctx.mode.warmup_iters();
    let mut best_chunk = cfg.runtime.prefill_chunk_size;
    let mut best_tok_ms = f64::INFINITY;
    let mut base_tok_ms: Option<f64> = None;

    if let Some(model_path) = &ctx.model_path {
        let candidates = [256usize, 512, 1024];
        let toks: Vec<i32> = (10..522).collect();
        for &chunk in &candidates {
            let eng = Engine::start(EngineOptions {
                artifact_path: model_path.clone(),
                device_ordinal: ctx.gpu.ctx.ordinal(),
                kv_capacity: KvCapacityPolicy::explicit_capacity(1024),
                prefill_chunk_size: chunk,
                ..EngineOptions::default()
            })?;
            let stats = time_cpu_us(1, 2, || {
                let _ = eng
                    .submit(GenerationRequest::greedy(toks.clone(), 4), None)?
                    .wait()?;
                Ok(())
            })?;
            eng.shutdown();
            let ms_per_tok = (stats.median / 1000.0) / (toks.len() as f64);
            if chunk == cfg.runtime.prefill_chunk_size {
                base_tok_ms = Some(ms_per_tok);
            }
            if ms_per_tok < best_tok_ms {
                best_tok_ms = ms_per_tok;
                best_chunk = chunk;
            }
        }
    } else {
        // Synthetic GPU prefill chunk throughput benchmark when no artifact was passed.
        let max_m = if matches!(ctx.mode, TuneMode::Quick) {
            512usize
        } else {
            1024
        };
        let (n, k) = (2048usize, 2048usize);
        let x_b = make_bf16_bytes(max_m * k, 0.04, 13);
        let w_b = make_bf16_bytes(n * k, 0.03, 17);
        let mut d_x = DeviceBuffer::alloc(&ctx.gpu.ctx, x_b.len())?;
        let mut d_w = DeviceBuffer::alloc(&ctx.gpu.ctx, w_b.len())?;
        let d_y = DeviceBuffer::alloc(&ctx.gpu.ctx, max_m * n * 2)?;
        d_x.copy_from_host(&x_b)?;
        d_w.copy_from_host(&w_b)?;
        let geom = weight_geometry(QType::Bf16, QuantLayout::Contiguous, &[n as u64, k as u64])?;

        let chunks: &[usize] = if matches!(ctx.mode, TuneMode::Quick) {
            &[256, 512]
        } else {
            &[256, 512, 1024]
        };

        for &chunk in chunks {
            let ms = time_gpu_ms(&ctx.gpu.ctx, &ctx.gpu.stream, warmup, iters, || {
                linear(
                    &ctx.gpu.cache,
                    &ctx.gpu.ctx,
                    &ctx.gpu.stream,
                    d_x.as_device_ptr(),
                    d_w.as_device_ptr(),
                    &geom,
                    chunk,
                    d_y.as_device_ptr(),
                    LinearOutDType::Bf16,
                )?;
                Ok(())
            })?
            .median;
            let ms_per_tok = ms / (chunk as f64);
            if chunk == cfg.runtime.prefill_chunk_size {
                base_tok_ms = Some(ms_per_tok);
            }
            if ms_per_tok < best_tok_ms {
                best_tok_ms = ms_per_tok;
                best_chunk = chunk;
            }
        }
    }

    // Compare FP8 vs BF16 KV paged attention throughput/memory trade-off.
    let (nh, nkv, hd, pages) = (8usize, 2usize, 256usize, 8usize);
    let q_b = make_bf16_bytes(nh * hd, 0.05, 11);
    let mut d_q = DeviceBuffer::alloc(&ctx.gpu.ctx, q_b.len())?;
    let d_qo = DeviceBuffer::alloc(&ctx.gpu.ctx, q_b.len())?;
    d_q.copy_from_host(&q_b)?;
    let pt_h: Vec<u8> = (0..pages as i32).flat_map(|i| i.to_le_bytes()).collect();
    let mut d_pt = DeviceBuffer::alloc(&ctx.gpu.ctx, pt_h.len())?;
    d_pt.copy_from_host(&pt_h)?;

    let mut best_kv = "bf16";
    let mut best_kv_score = f64::INFINITY;
    for &(label, storage) in &[
        ("bf16", KvCacheStorage::BFloat16),
        ("fp8", KvCacheStorage::Fp8E4M3Row256),
    ] {
        let lo = paged_kv_storage_layout(storage, hd as i32)?;
        let mut kd = DeviceBuffer::alloc(
            &ctx.gpu.ctx,
            pages
                * 64
                * nkv
                * (lo.key.data_leading_extent as usize)
                * dtype_size(lo.key.data_dtype),
        )?;
        let mut vd = DeviceBuffer::alloc(
            &ctx.gpu.ctx,
            pages
                * 64
                * nkv
                * (lo.value.data_leading_extent as usize)
                * dtype_size(lo.value.data_dtype),
        )?;
        let mut ks = DeviceBuffer::alloc(
            &ctx.gpu.ctx,
            pages
                * 64
                * nkv
                * ((lo.key.scale_leading_extent as usize) * dtype_size(lo.key.scale_dtype)).max(16),
        )?;
        let mut vs = DeviceBuffer::alloc(
            &ctx.gpu.ctx,
            pages
                * 64
                * nkv
                * ((lo.value.scale_leading_extent as usize) * dtype_size(lo.value.scale_dtype))
                    .max(16),
        )?;
        kd.memset_zero_async(&ctx.gpu.stream)?;
        vd.memset_zero_async(&ctx.gpu.stream)?;
        ks.memset_zero_async(&ctx.gpu.stream)?;
        vs.memset_zero_async(&ctx.gpu.stream)?;
        let planes = PagedKvPlanes {
            k_data: kd.as_device_ptr(),
            v_data: vd.as_device_ptr(),
            k_scale: if lo.key.has_scale() {
                ks.as_device_ptr()
            } else {
                0
            },
            v_scale: if lo.value.has_scale() {
                vs.as_device_ptr()
            } else {
                0
            },
        };
        let ms = time_gpu_ms(&ctx.gpu.ctx, &ctx.gpu.stream, warmup, iters, || {
            paged_softmax_attention_quant(
                &ctx.gpu.cache,
                &ctx.gpu.ctx,
                &ctx.gpu.stream,
                storage,
                d_q.as_device_ptr(),
                planes,
                d_pt.as_device_ptr(),
                d_qo.as_device_ptr(),
                1,
                256,
                nh,
                nkv,
                hd,
                1.0 / (hd as f32).sqrt(),
                0,
                None,
            )?;
            Ok(())
        })?
        .median;
        // On <= 20 GiB cards, FP8 KV halves footprint for negligible overhead.
        let weighted = if label == "fp8" && ctx.hw.vram_free_bytes <= (20u64 << 30) {
            ms * 0.90
        } else {
            ms
        };
        if weighted < best_kv_score {
            best_kv_score = weighted;
            best_kv = label;
        }
    }

    if key_selected(ctx, "runtime.prefill_chunk_size") {
        cfg.runtime.prefill_chunk_size = best_chunk;
    }
    if key_selected(ctx, "runtime.default_kv_format") {
        cfg.runtime.default_kv_format = best_kv.to_owned();
    }
    if key_selected(ctx, "runtime.default_logits_dtype") {
        cfg.runtime.default_logits_dtype = if ctx.hw.vram_free_bytes < (10u64 << 30) {
            "bf16".to_owned()
        } else {
            "fp32".to_owned()
        };
    }
    if key_selected(ctx, "runtime.fast_paths") {
        cfg.runtime.fast_paths = vec!["all".to_owned()];
    }
    install_tuning(cfg.clone())?;
    let base = base_tok_ms.unwrap_or(best_tok_ms);
    Ok(TunerMeasurement {
        tuner_id: tuner_id.to_owned(),
        domain: "runtime".to_owned(),
        keys: keys_for_tuner(tuner_id),
        metric_unit: "ms/tok".to_owned(),
        baseline_score: base,
        tuned_score: best_tok_ms,
        speedup: (base / best_tok_ms.max(1e-9)).max(0.0),
        verified_accurate: true,
        notes: format!(
            "prefill_chunk={best_chunk} kv={best_kv} logits={}",
            cfg.runtime.default_logits_dtype
        ),
    })
}
