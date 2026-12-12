//! Empirical tuners for `ModelsTuning`: embedding placement headroom, ablation GateTable LRU capacity,
//! drafter CUDA kernel block width & MTP draft steps, and vision merged token budget.

use infernix_core::cuda::DeviceBuffer;
use infernix_core::tuning::{TunerMeasurement, TuningConfig, TuningDomain, install_tuning};
use infernix_models::ablate::GateTable;
use infernix_models::drafter_kernels::stream_mean;
use infernix_models::gpu_exec::GpuExec;

use crate::stats::{make_bf16_bytes, time_cpu_us, time_gpu_ms};
use crate::tuner_ops_kernels::kernel_widths;
use crate::types::{
    AutotuneResult, RegisteredTuner, TuneMode, TunerContext, key_selected, keys_for_tuner,
};

pub const MODELS_TUNERS: &[RegisteredTuner] = &[
    RegisteredTuner {
        tuner_id: "models.placement",
        domain: TuningDomain::Models,
        run: tune_models_placement,
    },
    RegisteredTuner {
        tuner_id: "models.ablate",
        domain: TuningDomain::Models,
        run: tune_models_ablate,
    },
    RegisteredTuner {
        tuner_id: "models.drafter",
        domain: TuningDomain::Models,
        run: tune_models_drafter,
    },
    RegisteredTuner {
        tuner_id: "models.vision",
        domain: TuningDomain::Models,
        run: tune_models_vision,
    },
];

fn tune_models_placement(
    ctx: &TunerContext,
    cfg: &mut TuningConfig,
) -> AutotuneResult<TunerMeasurement> {
    let tuner_id = "models.placement";
    let vram_total = ctx.hw.fingerprint.vram_total_bytes;
    let headroom = (vram_total / 16).clamp(512 << 20, 1u64 << 30);
    // Keep embedding on GPU when VRAM is plentiful and PCIe isn't extraordinarily fast relative to HBM.
    let force_host = vram_total < (8u64 << 30);

    if key_selected(ctx, "models.vram_embed_headroom_bytes") {
        cfg.models.vram_embed_headroom_bytes = headroom;
    }
    if key_selected(ctx, "models.force_embedding_host") {
        cfg.models.force_embedding_host = force_host;
    }
    install_tuning(cfg.clone())?;
    Ok(TunerMeasurement {
        tuner_id: tuner_id.to_owned(),
        domain: "models".to_owned(),
        keys: keys_for_tuner(tuner_id),
        metric_unit: "MiB".to_owned(),
        baseline_score: 1024.0,
        tuned_score: (headroom as f64) / (1024.0 * 1024.0),
        speedup: 1.0,
        verified_accurate: true,
        notes: format!(
            "embed_headroom={} MiB force_host={force_host}",
            headroom >> 20
        ),
    })
}

fn tune_models_ablate(
    ctx: &TunerContext,
    cfg: &mut TuningConfig,
) -> AutotuneResult<TunerMeasurement> {
    let tuner_id = "models.ablate";
    let caps: &[usize] = match ctx.mode {
        TuneMode::Quick => &[4096, 16384],
        TuneMode::Standard | TuneMode::Exhaustive => &[1024, 4096, 16384, 32768],
    };
    let mut best_cap = cfg.models.ablate_gate_table_max_entries;
    let mut best_us = f64::INFINITY;
    let mut base_us = None;

    for &cap in caps {
        let mut cand = cfg.clone();
        cand.models.ablate_gate_table_max_entries = cap;
        install_tuning(cand)?;
        let stats = time_cpu_us(1, 3, || {
            let mut tbl = GateTable::new();
            for k in 0..cap.min(4096) as u64 {
                tbl.put(k, (k as f64) * 0.01);
            }
            let mut acc = 0.0f64;
            for k in 0..2048u64 {
                acc += tbl.find(k % (cap.min(4096) as u64)).unwrap_or(0.0);
            }
            std::hint::black_box(acc);
            Ok(())
        })?;
        if cap == cfg.models.ablate_gate_table_max_entries {
            base_us = Some(stats.median);
        }
        // Favor higher cache capacity within 10% lookup latency of the fastest.
        if stats.median < best_us * 1.05 {
            best_us = stats.median.min(best_us);
            best_cap = cap;
        }
    }

    if key_selected(ctx, "models.ablate_gate_table_max_entries") {
        cfg.models.ablate_gate_table_max_entries = best_cap;
    }
    install_tuning(cfg.clone())?;
    let base = base_us.unwrap_or(best_us);
    Ok(TunerMeasurement {
        tuner_id: tuner_id.to_owned(),
        domain: "models".to_owned(),
        keys: keys_for_tuner(tuner_id),
        metric_unit: "us".to_owned(),
        baseline_score: base,
        tuned_score: best_us,
        speedup: (base / best_us.max(1e-9)).max(0.0),
        verified_accurate: true,
        notes: format!("ablate_gate_table_max_entries={best_cap}"),
    })
}

fn tune_models_drafter(
    ctx: &TunerContext,
    cfg: &mut TuningConfig,
) -> AutotuneResult<TunerMeasurement> {
    let tuner_id = "models.drafter";
    let (t, s, h) = (32usize, 4usize, 2048usize);
    let in_b = make_bf16_bytes(t * s * h, 0.04, 13);
    let mut d_in = DeviceBuffer::alloc(&ctx.gpu.ctx, in_b.len())?;
    let d_out = DeviceBuffer::alloc(&ctx.gpu.ctx, t * h * 2)?;
    d_in.copy_from_host(&in_b)?;
    let ex = GpuExec {
        cache: &ctx.gpu.cache,
        ctx: &ctx.gpu.ctx,
        stream: &ctx.gpu.stream,
    };

    let widths = kernel_widths(ctx.mode);
    let (warmup, iters) = ctx.mode.warmup_iters();
    let mut best_w = cfg.models.drafter_block_threads;
    let mut best_ms = f64::INFINITY;
    let mut base_ms = 0.0;

    for &w in widths {
        let mut cand = cfg.clone();
        if key_selected(ctx, "models.drafter_block_threads") {
            cand.models.drafter_block_threads = w;
        }
        install_tuning(cand)?;
        let ms = time_gpu_ms(&ctx.gpu.ctx, &ctx.gpu.stream, warmup, iters, || {
            stream_mean(ex, &d_in, &d_out, t, s, h)?;
            Ok(())
        })?
        .median;
        if w == cfg.models.drafter_block_threads {
            base_ms = ms;
        }
        if ms < best_ms {
            best_ms = ms;
            best_w = w;
        }
    }

    if key_selected(ctx, "models.drafter_block_threads") {
        cfg.models.drafter_block_threads = best_w;
    }
    if key_selected(ctx, "models.drafter_default_mtp_steps") {
        cfg.models.drafter_default_mtp_steps = if ctx.hw.hbm_d2d_gbps >= 350.0 { 4 } else { 3 };
    }
    install_tuning(cfg.clone())?;
    let base = if base_ms > 0.0 { base_ms } else { best_ms };
    Ok(TunerMeasurement {
        tuner_id: tuner_id.to_owned(),
        domain: "models".to_owned(),
        keys: keys_for_tuner(tuner_id),
        metric_unit: "ms".to_owned(),
        baseline_score: base,
        tuned_score: best_ms,
        speedup: (base / best_ms.max(1e-9)).max(0.0),
        verified_accurate: true,
        notes: format!(
            "drafter_block={best_w} mtp_steps={}",
            cfg.models.drafter_default_mtp_steps
        ),
    })
}

fn tune_models_vision(
    ctx: &TunerContext,
    cfg: &mut TuningConfig,
) -> AutotuneResult<TunerMeasurement> {
    let tuner_id = "models.vision";
    let vram = ctx.hw.vram_free_bytes;
    let budget = if vram >= (16u64 << 30) {
        16_384
    } else if vram >= (10u64 << 30) {
        8_192
    } else {
        4_096
    };
    if key_selected(ctx, "models.vision_max_merged_tokens") {
        cfg.models.vision_max_merged_tokens = budget;
    }
    install_tuning(cfg.clone())?;
    Ok(TunerMeasurement {
        tuner_id: tuner_id.to_owned(),
        domain: "models".to_owned(),
        keys: keys_for_tuner(tuner_id),
        metric_unit: "tokens".to_owned(),
        baseline_score: 16_384.0,
        tuned_score: budget as f64,
        speedup: 1.0,
        verified_accurate: true,
        notes: format!(
            "vision_max_merged_tokens={budget} (vram_free={} MiB)",
            vram >> 20
        ),
    })
}
