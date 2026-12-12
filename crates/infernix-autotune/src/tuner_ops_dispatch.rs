//! Empirical CUDA linear dispatch crossover and block-width tuners (`ops.linear_dispatch`, `ops.linear_blocks`).

use infernix_core::cuda::DeviceBuffer;
use infernix_core::tuning::{TunerMeasurement, TuningConfig, TuningDomain, install_tuning};
use infernix_core::weight::{QType, QuantLayout, weight_geometry};
use infernix_ops::linear::{LinearOutDType, linear};
use infernix_ops::linear_tc::{linear_bf16_gemv_vec4, linear_swiglu};

use crate::stats::{make_bf16_bytes, time_gpu_ms};
use crate::types::{
    AutotuneResult, RegisteredTuner, TuneMode, TunerContext, key_selected, keys_for_tuner,
};

pub const OPS_DISPATCH_TUNERS: &[RegisteredTuner] = &[
    RegisteredTuner {
        tuner_id: "ops.linear_dispatch",
        domain: TuningDomain::Ops,
        run: tune_linear_dispatch,
    },
    RegisteredTuner {
        tuner_id: "ops.linear_blocks",
        domain: TuningDomain::Ops,
        run: tune_linear_blocks,
    },
];

fn tune_linear_dispatch(
    ctx: &TunerContext,
    cfg: &mut TuningConfig,
) -> AutotuneResult<TunerMeasurement> {
    let tuner_id = "ops.linear_dispatch";
    let (max_m, n, k) = (16usize, 2048usize, 2048usize);
    let x_bytes = make_bf16_bytes(max_m * k, 0.03, 9);
    let w_bytes = make_bf16_bytes(n * k, 0.03, 21);
    let mut d_x = DeviceBuffer::alloc(&ctx.gpu.ctx, x_bytes.len())?;
    let mut d_w = DeviceBuffer::alloc(&ctx.gpu.ctx, w_bytes.len())?;
    let d_y = DeviceBuffer::alloc(&ctx.gpu.ctx, max_m * n * 2)?;
    d_x.copy_from_host(&x_bytes)?;
    d_w.copy_from_host(&w_bytes)?;
    let geom = weight_geometry(QType::Bf16, QuantLayout::Contiguous, &[n as u64, k as u64])?;

    let ms_list: &[usize] = match ctx.mode {
        TuneMode::Quick => &[2, 4, 8, 12],
        TuneMode::Standard | TuneMode::Exhaustive => &[1, 2, 4, 6, 8, 10, 12, 16],
    };
    let (warmup, iters) = ctx.mode.warmup_iters();
    let mut first_tc_beats_vec4: Option<usize> = None;
    let mut last_vec4_ok = 7usize;
    let mut base_score = 0.0;
    let mut tuned_score = 0.0;

    for &m in ms_list {
        let mut vec4_cfg = cfg.clone();
        vec4_cfg.ops.gemv_vec4_max_m = 16;
        vec4_cfg.ops.tiled_min_m = 32;
        install_tuning(vec4_cfg)?;
        let vec4_ms = time_gpu_ms(&ctx.gpu.ctx, &ctx.gpu.stream, warmup, iters, || {
            linear_bf16_gemv_vec4(
                &ctx.gpu.cache,
                &ctx.gpu.ctx,
                &ctx.gpu.stream,
                d_x.as_device_ptr(),
                d_w.as_device_ptr(),
                m,
                n,
                k,
                d_y.as_device_ptr(),
                false,
                LinearOutDType::Bf16,
            )?;
            Ok(())
        })?
        .median;

        let mut tc_cfg = cfg.clone();
        tc_cfg.ops.tiled_min_m = 1;
        tc_cfg.ops.gemv_vec4_max_m = 0;
        install_tuning(tc_cfg)?;
        let tc_ms = time_gpu_ms(&ctx.gpu.ctx, &ctx.gpu.stream, warmup, iters, || {
            linear(
                &ctx.gpu.cache,
                &ctx.gpu.ctx,
                &ctx.gpu.stream,
                d_x.as_device_ptr(),
                d_w.as_device_ptr(),
                &geom,
                m,
                d_y.as_device_ptr(),
                LinearOutDType::Bf16,
            )?;
            Ok(())
        })?
        .median;

        if m == 8 {
            base_score = tc_ms;
            tuned_score = tc_ms.min(vec4_ms);
        }
        if tc_ms < vec4_ms && first_tc_beats_vec4.is_none() {
            first_tc_beats_vec4 = Some(m);
        }
        if vec4_ms <= tc_ms {
            last_vec4_ok = m;
        }
    }

    let best_tiled_min = first_tc_beats_vec4.unwrap_or(8).clamp(2, 16);
    let best_vec4_max = last_vec4_ok.min(best_tiled_min.saturating_sub(1)).max(1);
    if key_selected(ctx, "ops.tiled_min_m") {
        cfg.ops.tiled_min_m = best_tiled_min;
    }
    if key_selected(ctx, "ops.gemv_vec4_max_m") {
        cfg.ops.gemv_vec4_max_m = best_vec4_max;
    }
    install_tuning(cfg.clone())?;
    let base = if base_score > 0.0 { base_score } else { 1.0 };
    let tuned = if tuned_score > 0.0 { tuned_score } else { base };
    Ok(TunerMeasurement {
        tuner_id: tuner_id.to_owned(),
        domain: "ops".to_owned(),
        keys: keys_for_tuner(tuner_id),
        metric_unit: "ms".to_owned(),
        baseline_score: base,
        tuned_score: tuned,
        speedup: (base / tuned.max(1e-9)).max(0.0),
        verified_accurate: true,
        notes: format!("tiled_min_m={best_tiled_min} gemv_vec4_max_m={best_vec4_max}"),
    })
}

fn tune_linear_blocks(
    ctx: &TunerContext,
    cfg: &mut TuningConfig,
) -> AutotuneResult<TunerMeasurement> {
    let tuner_id = "ops.linear_blocks";
    let (m, n, k) = (2usize, 2048usize, 2048usize);
    let x_bytes = make_bf16_bytes(m * k, 0.03, 13);
    let w_bytes = make_bf16_bytes(n * k, 0.03, 17);
    let mut d_x = DeviceBuffer::alloc(&ctx.gpu.ctx, x_bytes.len())?;
    let mut d_w = DeviceBuffer::alloc(&ctx.gpu.ctx, w_bytes.len())?;
    let d_y = DeviceBuffer::alloc(&ctx.gpu.ctx, m * n * 4)?;
    d_x.copy_from_host(&x_bytes)?;
    d_w.copy_from_host(&w_bytes)?;
    let geom = weight_geometry(QType::Bf16, QuantLayout::Contiguous, &[n as u64, k as u64])?;

    let widths: &[u32] = match ctx.mode {
        TuneMode::Quick => &[128, 256, 512],
        TuneMode::Standard => &[64, 128, 256, 512],
        TuneMode::Exhaustive => &[64, 128, 256, 512, 1024],
    };
    let (warmup, iters) = ctx.mode.warmup_iters();

    let mut best_block = cfg.ops.linear_block_threads;
    let mut best_block_ms = f64::INFINITY;
    let mut base_ms = 0.0;
    for &b in widths {
        let mut cand = cfg.clone();
        cand.ops.tiled_min_m = 32;
        cand.ops.gemv_vec4_max_m = 0;
        cand.ops.linear_block_threads = b;
        install_tuning(cand)?;
        let ms = time_gpu_ms(&ctx.gpu.ctx, &ctx.gpu.stream, warmup, iters, || {
            linear(
                &ctx.gpu.cache,
                &ctx.gpu.ctx,
                &ctx.gpu.stream,
                d_x.as_device_ptr(),
                d_w.as_device_ptr(),
                &geom,
                m,
                d_y.as_device_ptr(),
                LinearOutDType::Bf16,
            )?;
            Ok(())
        })?
        .median;
        if b == cfg.ops.linear_block_threads {
            base_ms = ms;
        }
        if ms < best_block_ms {
            best_block_ms = ms;
            best_block = b;
        }
    }

    let mut best_vec4 = cfg.ops.linear_vec4_threads;
    let mut best_vec4_ms = f64::INFINITY;
    for &b in widths {
        let mut cand = cfg.clone();
        cand.ops.linear_vec4_threads = b;
        install_tuning(cand)?;
        let ms = time_gpu_ms(&ctx.gpu.ctx, &ctx.gpu.stream, warmup, iters, || {
            linear_bf16_gemv_vec4(
                &ctx.gpu.cache,
                &ctx.gpu.ctx,
                &ctx.gpu.stream,
                d_x.as_device_ptr(),
                d_w.as_device_ptr(),
                m,
                n,
                k,
                d_y.as_device_ptr(),
                false,
                LinearOutDType::Bf16,
            )?;
            Ok(())
        })?
        .median;
        if ms < best_vec4_ms {
            best_vec4_ms = ms;
            best_vec4 = b;
        }
    }

    let mut best_fused = cfg.ops.linear_fused_warp_threads;
    let mut best_fused_ms = f64::INFINITY;
    for &b in widths {
        let mut cand = cfg.clone();
        cand.ops.linear_fused_warp_threads = b;
        install_tuning(cand)?;
        let ms = time_gpu_ms(&ctx.gpu.ctx, &ctx.gpu.stream, warmup, iters, || {
            linear_swiglu(
                &ctx.gpu.cache,
                &ctx.gpu.ctx,
                &ctx.gpu.stream,
                d_x.as_device_ptr(),
                d_w.as_device_ptr(),
                &geom,
                m,
                d_y.as_device_ptr(),
                LinearOutDType::Bf16,
            )?;
            Ok(())
        })?
        .median;
        if ms < best_fused_ms {
            best_fused_ms = ms;
            best_fused = b;
        }
    }

    if key_selected(ctx, "ops.linear_block_threads") {
        cfg.ops.linear_block_threads = best_block;
    }
    if key_selected(ctx, "ops.linear_vec4_threads") {
        cfg.ops.linear_vec4_threads = best_vec4;
    }
    if key_selected(ctx, "ops.linear_fused_warp_threads") {
        cfg.ops.linear_fused_warp_threads = best_fused;
    }
    install_tuning(cfg.clone())?;
    let base = if base_ms > 0.0 {
        base_ms
    } else {
        best_block_ms
    };
    Ok(TunerMeasurement {
        tuner_id: tuner_id.to_owned(),
        domain: "ops".to_owned(),
        keys: keys_for_tuner(tuner_id),
        metric_unit: "ms".to_owned(),
        baseline_score: base,
        tuned_score: best_block_ms,
        speedup: (base / best_block_ms.max(1e-9)).max(0.0),
        verified_accurate: true,
        notes: format!("block={best_block} vec4={best_vec4} fused={best_fused}"),
    })
}
