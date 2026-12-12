//! Empirical tuners for `CoreTuning` compute & allocation settings:
//! NVRTC/JIT flags, CUDA VMM granularity, and VRAM safety margins.

use infernix_core::cuda::DeviceBuffer;
use infernix_core::cuda::vmm::VmmArena;
use infernix_core::tuning::{TunerMeasurement, TuningConfig, TuningDomain, install_tuning};
use infernix_core::weight::{QType, QuantLayout, weight_geometry};
use infernix_ops::KernelCache;
use infernix_ops::linear::{LinearOutDType, linear};
use infernix_ops::norm_rope::{RmsEpilogue, rmsnorm_bf16};

use crate::stats::{make_bf16_bytes, read_bf16_device, time_cpu_us, time_gpu_ms, verify_close};
use crate::types::{
    AutotuneResult, RegisteredTuner, TuneMode, TunerContext, key_selected, keys_for_tuner,
};

pub const CORE_COMPUTE_TUNERS: &[RegisteredTuner] = &[
    RegisteredTuner {
        tuner_id: "core.nvrtc_jit",
        domain: TuningDomain::Core,
        run: tune_nvrtc_jit,
    },
    RegisteredTuner {
        tuner_id: "core.vmm",
        domain: TuningDomain::Core,
        run: tune_vmm,
    },
    RegisteredTuner {
        tuner_id: "core.memory",
        domain: TuningDomain::Core,
        run: tune_memory,
    },
];

fn tune_nvrtc_jit(ctx: &TunerContext, cfg: &mut TuningConfig) -> AutotuneResult<TunerMeasurement> {
    let tuner_id = "core.nvrtc_jit";
    let (m, n, k) = (64usize, 1024usize, 1024usize);
    let x_bytes = make_bf16_bytes(m * k, 0.04, 13);
    let w_bytes = make_bf16_bytes(n * k, 0.03, 17);
    let rn_w_bytes = make_bf16_bytes(n, 0.05, 19);
    let mut d_x = DeviceBuffer::alloc(&ctx.gpu.ctx, x_bytes.len())?;
    let mut d_w = DeviceBuffer::alloc(&ctx.gpu.ctx, w_bytes.len())?;
    let mut d_rn_w = DeviceBuffer::alloc(&ctx.gpu.ctx, rn_w_bytes.len())?;
    let d_y = DeviceBuffer::alloc(&ctx.gpu.ctx, m * n * 2)?;
    let d_rn_out = DeviceBuffer::alloc(&ctx.gpu.ctx, m * n * 2)?;
    d_x.copy_from_host(&x_bytes)?;
    d_w.copy_from_host(&w_bytes)?;
    d_rn_w.copy_from_host(&rn_w_bytes)?;
    let geom = weight_geometry(QType::Bf16, QuantLayout::Contiguous, &[n as u64, k as u64])?;

    let mut strict_cfg = cfg.clone();
    strict_cfg.core.nvrtc_fmad = false;
    strict_cfg.core.nvrtc_ftz = false;
    strict_cfg.core.nvrtc_dopt = false;
    strict_cfg.core.nvrtc_extra_vectorization = false;
    strict_cfg.core.nvrtc_max_registers = 0;
    install_tuning(strict_cfg)?;
    let ref_cache = KernelCache::new();
    linear(
        &ref_cache,
        &ctx.gpu.ctx,
        &ctx.gpu.stream,
        d_x.as_device_ptr(),
        d_w.as_device_ptr(),
        &geom,
        m,
        d_y.as_device_ptr(),
        LinearOutDType::Bf16,
    )?;
    rmsnorm_bf16(
        &ref_cache,
        &ctx.gpu.ctx,
        &ctx.gpu.stream,
        d_y.as_device_ptr(),
        d_rn_w.as_device_ptr(),
        None,
        d_rn_out.as_device_ptr(),
        m,
        n,
        1e-6,
        RmsEpilogue::Plain,
    )?;
    ctx.gpu.stream.synchronize()?;
    let ref_out = read_bf16_device(&d_rn_out, m * n)?;

    let mut candidates = vec![
        (4u32, 0u32, true, true, true, true),
        (4, 0, true, false, true, true),
        (4, 0, true, true, false, false),
    ];
    if !matches!(ctx.mode, TuneMode::Quick) {
        candidates.extend([
            (3, 0, true, true, true, true),
            (4, 128, true, true, true, true),
            (4, 96, true, true, true, true),
        ]);
    }
    if matches!(ctx.mode, TuneMode::Exhaustive) {
        candidates.extend([
            (2, 0, true, true, true, true),
            (4, 64, true, true, true, true),
            (4, 0, false, false, true, true),
        ]);
    }

    let (warmup, iters) = ctx.mode.warmup_iters();
    let baseline_preset = (
        cfg.core.nvrtc_opt_level,
        cfg.core.nvrtc_max_registers,
        cfg.core.nvrtc_dopt,
        cfg.core.nvrtc_extra_vectorization,
        cfg.core.nvrtc_fmad,
        cfg.core.nvrtc_ftz,
    );
    if !candidates.contains(&baseline_preset) {
        candidates.insert(0, baseline_preset);
    }

    let mut baseline_ms = None;
    let mut best_ms = f64::INFINITY;
    let mut best_preset = baseline_preset;
    for preset in candidates {
        let mut cand = cfg.clone();
        if key_selected(ctx, "core.nvrtc_opt_level") {
            cand.core.nvrtc_opt_level = preset.0;
        }
        if key_selected(ctx, "core.nvrtc_max_registers") {
            cand.core.nvrtc_max_registers = preset.1;
        }
        if key_selected(ctx, "core.nvrtc_dopt") {
            cand.core.nvrtc_dopt = preset.2;
        }
        if key_selected(ctx, "core.nvrtc_extra_vectorization") {
            cand.core.nvrtc_extra_vectorization = preset.3;
        }
        if key_selected(ctx, "core.nvrtc_fmad") {
            cand.core.nvrtc_fmad = preset.4;
        }
        if key_selected(ctx, "core.nvrtc_ftz") {
            cand.core.nvrtc_ftz = preset.5;
        }
        if cand.validate().is_err() {
            continue;
        }
        install_tuning(cand)?;
        let kc = KernelCache::new();
        let stats = time_gpu_ms(&ctx.gpu.ctx, &ctx.gpu.stream, warmup, iters, || {
            linear(
                &kc,
                &ctx.gpu.ctx,
                &ctx.gpu.stream,
                d_x.as_device_ptr(),
                d_w.as_device_ptr(),
                &geom,
                m,
                d_y.as_device_ptr(),
                LinearOutDType::Bf16,
            )?;
            rmsnorm_bf16(
                &kc,
                &ctx.gpu.ctx,
                &ctx.gpu.stream,
                d_y.as_device_ptr(),
                d_rn_w.as_device_ptr(),
                None,
                d_rn_out.as_device_ptr(),
                m,
                n,
                1e-6,
                RmsEpilogue::Plain,
            )?;
            Ok(())
        })?;
        let out = read_bf16_device(&d_rn_out, m * n)?;
        if verify_close(tuner_id, &ref_out, &out, 0.25, 2e-2).is_err() {
            continue;
        }
        if preset == baseline_preset {
            baseline_ms = Some(stats.median);
        }
        if stats.median < best_ms {
            best_ms = stats.median;
            best_preset = preset;
        }
    }
    if !best_ms.is_finite() {
        return Err(crate::types::AutotuneError::VerificationFailed {
            tuner_id: tuner_id.to_owned(),
            reason: "no NVRTC preset passed accuracy verification".to_owned(),
        });
    }

    if key_selected(ctx, "core.nvrtc_opt_level") {
        cfg.core.nvrtc_opt_level = best_preset.0;
    }
    if key_selected(ctx, "core.nvrtc_max_registers") {
        cfg.core.nvrtc_max_registers = best_preset.1;
    }
    if key_selected(ctx, "core.nvrtc_dopt") {
        cfg.core.nvrtc_dopt = best_preset.2;
    }
    if key_selected(ctx, "core.nvrtc_extra_vectorization") {
        cfg.core.nvrtc_extra_vectorization = best_preset.3;
    }
    if key_selected(ctx, "core.nvrtc_fmad") {
        cfg.core.nvrtc_fmad = best_preset.4;
    }
    if key_selected(ctx, "core.nvrtc_ftz") {
        cfg.core.nvrtc_ftz = best_preset.5;
    }
    install_tuning(cfg.clone())?;
    let base = baseline_ms.unwrap_or(best_ms);
    Ok(TunerMeasurement {
        tuner_id: tuner_id.to_owned(),
        domain: "core".to_owned(),
        keys: keys_for_tuner(tuner_id),
        metric_unit: "ms".to_owned(),
        baseline_score: base,
        tuned_score: best_ms,
        speedup: (base / best_ms.max(1e-9)).max(0.0),
        verified_accurate: true,
        notes: format!(
            "opt={} maxr={} dopt={} vec={} fmad={} ftz={}",
            best_preset.0,
            best_preset.1,
            best_preset.2,
            best_preset.3,
            best_preset.4,
            best_preset.5
        ),
    })
}

fn tune_vmm(ctx: &TunerContext, cfg: &mut TuningConfig) -> AutotuneResult<TunerMeasurement> {
    let tuner_id = "core.vmm";
    if !ctx.gpu.ctx.info().vmm_supported {
        return Ok(TunerMeasurement {
            tuner_id: tuner_id.to_owned(),
            domain: "core".to_owned(),
            keys: keys_for_tuner(tuner_id),
            metric_unit: "us".to_owned(),
            baseline_score: 0.0,
            tuned_score: 0.0,
            speedup: 1.0,
            verified_accurate: true,
            notes: "CUDA VMM unsupported on device; kept defaults".to_owned(),
        });
    }
    let mults: &[usize] = match ctx.mode {
        TuneMode::Quick => &[1, 4],
        TuneMode::Standard => &[1, 2, 4, 8],
        TuneMode::Exhaustive => &[1, 2, 4, 8, 16],
    };
    let span_bytes = 32usize << 20;
    let baseline_pair = (
        cfg.core.vmm_use_recommended_granularity,
        cfg.core.vmm_chunk_granularity_mult,
    );
    let mut best_pair = baseline_pair;
    let mut baseline_us = None;
    let mut best_us = f64::INFINITY;

    for rec in [false, true] {
        for &mult in mults {
            let mut cand = cfg.clone();
            if key_selected(ctx, "core.vmm_use_recommended_granularity") {
                cand.core.vmm_use_recommended_granularity = rec;
            }
            if key_selected(ctx, "core.vmm_chunk_granularity_mult") {
                cand.core.vmm_chunk_granularity_mult = mult;
            }
            if cand.validate().is_err() {
                continue;
            }
            install_tuning(cand)?;
            let stats = time_cpu_us(1, 3, || {
                let mut arena = VmmArena::reserve(&ctx.gpu.ctx, span_bytes)?;
                arena.grow_to(span_bytes)?;
                Ok(())
            })?;
            if (rec, mult) == baseline_pair {
                baseline_us = Some(stats.median);
            }
            if stats.median < best_us {
                best_us = stats.median;
                best_pair = (rec, mult);
            }
        }
    }
    if !best_us.is_finite() {
        return Err(crate::types::AutotuneError::VerificationFailed {
            tuner_id: tuner_id.to_owned(),
            reason: "no VMM granularity candidate succeeded".to_owned(),
        });
    }

    if key_selected(ctx, "core.vmm_use_recommended_granularity") {
        cfg.core.vmm_use_recommended_granularity = best_pair.0;
    }
    if key_selected(ctx, "core.vmm_chunk_granularity_mult") {
        cfg.core.vmm_chunk_granularity_mult = best_pair.1;
    }
    install_tuning(cfg.clone())?;
    let base = baseline_us.unwrap_or(best_us);
    Ok(TunerMeasurement {
        tuner_id: tuner_id.to_owned(),
        domain: "core".to_owned(),
        keys: keys_for_tuner(tuner_id),
        metric_unit: "us".to_owned(),
        baseline_score: base,
        tuned_score: best_us,
        speedup: (base / best_us.max(1e-9)).max(0.0),
        verified_accurate: true,
        notes: format!("recommended={} mult={}", best_pair.0, best_pair.1),
    })
}

fn tune_memory(ctx: &TunerContext, cfg: &mut TuningConfig) -> AutotuneResult<TunerMeasurement> {
    let tuner_id = "core.memory";
    let probe_bytes = 64u64 << 20;
    let before = ctx.gpu.ctx.mem_info()?.free_bytes as u64;
    let _buf = DeviceBuffer::alloc(&ctx.gpu.ctx, probe_bytes as usize)?;
    let after = ctx.gpu.ctx.mem_info()?.free_bytes as u64;
    let observed_delta = before.saturating_sub(after);
    let slack = probe_bytes.abs_diff(observed_delta).max(16 << 20);
    drop(_buf);

    let vram_total = ctx.hw.fingerprint.vram_total_bytes;
    let driver_overhead = observed_delta.saturating_sub(probe_bytes);
    let target_margin =
        ((vram_total / 96).saturating_add(driver_overhead)).clamp(96 << 20, 384 << 20);
    let target_spill = slack.clamp(24 << 20, 128 << 20);
    let default_margin_mib =
        (TuningConfig::default().core.past_budget_margin_bytes as f64) / (1024.0 * 1024.0);

    if key_selected(ctx, "core.past_budget_margin_bytes") {
        cfg.core.past_budget_margin_bytes = target_margin;
    }
    if key_selected(ctx, "core.spill_tolerance_bytes") {
        cfg.core.spill_tolerance_bytes = target_spill;
    }
    install_tuning(cfg.clone())?;
    Ok(TunerMeasurement {
        tuner_id: tuner_id.to_owned(),
        domain: "core".to_owned(),
        keys: keys_for_tuner(tuner_id),
        metric_unit: "MiB".to_owned(),
        baseline_score: default_margin_mib,
        tuned_score: (target_margin as f64) / (1024.0 * 1024.0),
        speedup: 1.0,
        verified_accurate: true,
        notes: format!(
            "hw-calibrated margin={} MiB spill_tol={} MiB (64MiB delta={} MiB)",
            target_margin >> 20,
            target_spill >> 20,
            observed_delta >> 20
        ),
    })
}
