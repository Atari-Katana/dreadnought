//! Empirical CUDA Tensor Core tile tuners for BF16 and quantized GEMM (`ops.*_tc_tile`).

use half::bf16;
use infernix_core::cuda::DeviceBuffer;
use infernix_core::tuning::{TunerMeasurement, TuningConfig, TuningDomain, install_tuning};
use infernix_core::weight::{QType, QuantLayout, WeightGeometry, weight_geometry};
use infernix_ops::linear::{LinearOutDType, linear};
use infernix_ops::linear_tc::linear_quant_tiled_tc;
use infernix_ops::lossless::lossless_linear;

use crate::stats::{make_bf16_bytes, read_f32_device, time_gpu_ms, verify_close};
use crate::types::{
    AutotuneResult, RegisteredTuner, TuneMode, TunerContext, key_selected, keys_for_tuner,
};

pub const OPS_TC_TUNERS: &[RegisteredTuner] = &[
    RegisteredTuner {
        tuner_id: "ops.bf16_tc_tile",
        domain: TuningDomain::Ops,
        run: tune_bf16_tc_tile,
    },
    RegisteredTuner {
        tuner_id: "ops.quant_tc_tile",
        domain: TuningDomain::Ops,
        run: tune_quant_tc_tile,
    },
];

fn build_fp8_row_weights(n: usize, k: usize) -> AutotuneResult<(WeightGeometry, Vec<u8>)> {
    let geom = weight_geometry(
        QType::Fp8E4M3FnRowBf16,
        QuantLayout::RowScale,
        &[n as u64, k as u64],
    )?;
    let mut raw = vec![0u8; geom.bytes as usize];
    for r in 0..n {
        let row_off = r * k;
        for c in 0..k {
            let mag = 0x30u8 + (((r + c) % 12) as u8);
            let sign = if (r ^ c).is_multiple_of(3) { 0x80 } else { 0 };
            raw[row_off + c] = mag | sign;
        }
    }
    let scale_off = geom.scale_offset as usize;
    for r in 0..n {
        let s_bits = bf16::from_f32(0.03 + ((r % 7) as f32) * 0.005).to_bits();
        raw[scale_off + r * 2..scale_off + r * 2 + 2].copy_from_slice(&s_bits.to_le_bytes());
    }
    Ok((geom, raw))
}

fn tune_bf16_tc_tile(
    ctx: &TunerContext,
    cfg: &mut TuningConfig,
) -> AutotuneResult<TunerMeasurement> {
    let tuner_id = "ops.bf16_tc_tile";
    let (m, n, k) = (128usize, 2048usize, 2048usize);
    let x_bytes = make_bf16_bytes(m * k, 0.035, 11);
    let w_bytes = make_bf16_bytes(n * k, 0.03, 19);
    let mut d_x = DeviceBuffer::alloc(&ctx.gpu.ctx, x_bytes.len())?;
    let mut d_w = DeviceBuffer::alloc(&ctx.gpu.ctx, w_bytes.len())?;
    let d_y = DeviceBuffer::alloc(&ctx.gpu.ctx, m * n * 4)?;
    d_x.copy_from_host(&x_bytes)?;
    d_w.copy_from_host(&w_bytes)?;
    let geom = weight_geometry(QType::Bf16, QuantLayout::Contiguous, &[n as u64, k as u64])?;

    let (vm, vn, vk) = (70usize, 130usize, 128usize);
    let vx = make_bf16_bytes(vm * vk, 0.04, 5);
    let vw = make_bf16_bytes(vn * vk, 0.04, 7);
    let mut d_vx = DeviceBuffer::alloc(&ctx.gpu.ctx, vx.len())?;
    let mut d_vw = DeviceBuffer::alloc(&ctx.gpu.ctx, vw.len())?;
    let d_vref = DeviceBuffer::alloc(&ctx.gpu.ctx, vm * vn * 4)?;
    let d_vy = DeviceBuffer::alloc(&ctx.gpu.ctx, vm * vn * 4)?;
    d_vx.copy_from_host(&vx)?;
    d_vw.copy_from_host(&vw)?;
    let vgeom = weight_geometry(
        QType::Bf16,
        QuantLayout::Contiguous,
        &[vn as u64, vk as u64],
    )?;
    lossless_linear(
        &ctx.gpu.cache,
        &ctx.gpu.ctx,
        &ctx.gpu.stream,
        d_vx.as_device_ptr(),
        d_vw.as_device_ptr(),
        &vgeom,
        vm,
        d_vref.as_device_ptr(),
        LinearOutDType::F32,
    )?;
    ctx.gpu.stream.synchronize()?;
    let ref_vals = read_f32_device(&d_vref, vm * vn)?;

    let mut tiles = vec![
        (32u32, 64u32, 64u32, 2u32, 2u32),
        (64, 64, 64, 4, 2),
        (64, 128, 64, 4, 2),
        (64, 64, 64, 2, 4),
    ];
    if !matches!(ctx.mode, TuneMode::Quick) {
        tiles.extend([(32, 64, 32, 2, 2), (32, 128, 64, 2, 4), (128, 64, 64, 4, 2)]);
    }
    if matches!(ctx.mode, TuneMode::Exhaustive) {
        tiles.extend([
            (64, 96, 64, 4, 2),
            (96, 64, 64, 4, 2),
            (64, 128, 32, 4, 4),
            (128, 128, 64, 4, 4),
        ]);
    }

    let base_tile = (
        cfg.ops.bf16_tc_bm,
        cfg.ops.bf16_tc_bn,
        cfg.ops.bf16_tc_bk,
        cfg.ops.bf16_tc_warps_m,
        cfg.ops.bf16_tc_warps_n,
    );
    if !tiles.contains(&base_tile) {
        tiles.insert(0, base_tile);
    }

    let (warmup, iters) = ctx.mode.warmup_iters();
    let mut base_ms = None;
    let mut best_ms = f64::INFINITY;
    let mut best_tile = base_tile;

    for tile in tiles {
        let mut cand = cfg.clone();
        if key_selected(ctx, "ops.bf16_tc_bm") {
            cand.ops.bf16_tc_bm = tile.0;
        }
        if key_selected(ctx, "ops.bf16_tc_bn") {
            cand.ops.bf16_tc_bn = tile.1;
        }
        if key_selected(ctx, "ops.bf16_tc_bk") {
            cand.ops.bf16_tc_bk = tile.2;
        }
        if key_selected(ctx, "ops.bf16_tc_warps_m") {
            cand.ops.bf16_tc_warps_m = tile.3;
        }
        if key_selected(ctx, "ops.bf16_tc_warps_n") {
            cand.ops.bf16_tc_warps_n = tile.4;
        }
        cand.ops.tiled_min_m = 2;
        if cand.validate().is_err() {
            continue;
        }
        install_tuning(cand)?;
        linear(
            &ctx.gpu.cache,
            &ctx.gpu.ctx,
            &ctx.gpu.stream,
            d_vx.as_device_ptr(),
            d_vw.as_device_ptr(),
            &vgeom,
            vm,
            d_vy.as_device_ptr(),
            LinearOutDType::F32,
        )?;
        ctx.gpu.stream.synchronize()?;
        let got = read_f32_device(&d_vy, vm * vn)?;
        if verify_close(tuner_id, &ref_vals, &got, 0.25, 1e-2).is_err() {
            continue;
        }

        let stats = time_gpu_ms(&ctx.gpu.ctx, &ctx.gpu.stream, warmup, iters, || {
            linear(
                &ctx.gpu.cache,
                &ctx.gpu.ctx,
                &ctx.gpu.stream,
                d_x.as_device_ptr(),
                d_w.as_device_ptr(),
                &geom,
                m,
                d_y.as_device_ptr(),
                LinearOutDType::F32,
            )?;
            Ok(())
        })?;
        if tile == base_tile {
            base_ms = Some(stats.median);
        }
        if stats.median < best_ms {
            best_ms = stats.median;
            best_tile = tile;
        }
    }
    if !best_ms.is_finite() {
        return Err(crate::types::AutotuneError::VerificationFailed {
            tuner_id: tuner_id.to_owned(),
            reason: "no BF16 Tensor Core tile candidate passed accuracy check".to_owned(),
        });
    }

    if key_selected(ctx, "ops.bf16_tc_bm") {
        cfg.ops.bf16_tc_bm = best_tile.0;
    }
    if key_selected(ctx, "ops.bf16_tc_bn") {
        cfg.ops.bf16_tc_bn = best_tile.1;
    }
    if key_selected(ctx, "ops.bf16_tc_bk") {
        cfg.ops.bf16_tc_bk = best_tile.2;
    }
    if key_selected(ctx, "ops.bf16_tc_warps_m") {
        cfg.ops.bf16_tc_warps_m = best_tile.3;
    }
    if key_selected(ctx, "ops.bf16_tc_warps_n") {
        cfg.ops.bf16_tc_warps_n = best_tile.4;
    }
    install_tuning(cfg.clone())?;
    let base = base_ms.unwrap_or(best_ms);
    Ok(TunerMeasurement {
        tuner_id: tuner_id.to_owned(),
        domain: "ops".to_owned(),
        keys: keys_for_tuner(tuner_id),
        metric_unit: "ms".to_owned(),
        baseline_score: base,
        tuned_score: best_ms,
        speedup: (base / best_ms.max(1e-9)).max(0.0),
        verified_accurate: true,
        notes: format!(
            "tile={}x{}x{} warps={}x{}",
            best_tile.0, best_tile.1, best_tile.2, best_tile.3, best_tile.4
        ),
    })
}

fn tune_quant_tc_tile(
    ctx: &TunerContext,
    cfg: &mut TuningConfig,
) -> AutotuneResult<TunerMeasurement> {
    let tuner_id = "ops.quant_tc_tile";
    let (m, n, k) = (128usize, 2048usize, 2048usize);
    let x_bytes = make_bf16_bytes(m * k, 0.04, 13);
    let (geom, w_bytes) = build_fp8_row_weights(n, k)?;
    let mut d_x = DeviceBuffer::alloc(&ctx.gpu.ctx, x_bytes.len())?;
    let mut d_w = DeviceBuffer::alloc(&ctx.gpu.ctx, w_bytes.len())?;
    let d_y = DeviceBuffer::alloc(&ctx.gpu.ctx, m * n * 4)?;
    d_x.copy_from_host(&x_bytes)?;
    d_w.copy_from_host(&w_bytes)?;

    let (vm, vn, vk) = (36usize, 96usize, 128usize);
    let vx = make_bf16_bytes(vm * vk, 0.04, 3);
    let (vgeom, vw) = build_fp8_row_weights(vn, vk)?;
    let mut d_vx = DeviceBuffer::alloc(&ctx.gpu.ctx, vx.len())?;
    let mut d_vw = DeviceBuffer::alloc(&ctx.gpu.ctx, vw.len())?;
    let d_vref = DeviceBuffer::alloc(&ctx.gpu.ctx, vm * vn * 4)?;
    let d_vy = DeviceBuffer::alloc(&ctx.gpu.ctx, vm * vn * 4)?;
    d_vx.copy_from_host(&vx)?;
    d_vw.copy_from_host(&vw)?;
    lossless_linear(
        &ctx.gpu.cache,
        &ctx.gpu.ctx,
        &ctx.gpu.stream,
        d_vx.as_device_ptr(),
        d_vw.as_device_ptr(),
        &vgeom,
        vm,
        d_vref.as_device_ptr(),
        LinearOutDType::F32,
    )?;
    ctx.gpu.stream.synchronize()?;
    let ref_vals = read_f32_device(&d_vref, vm * vn)?;

    let mut tiles = vec![
        (32u32, 64u32, 64u32, 2u32, 2u32),
        (64, 64, 64, 4, 2),
        (64, 128, 64, 4, 2),
    ];
    if !matches!(ctx.mode, TuneMode::Quick) {
        tiles.extend([(32, 128, 64, 2, 4), (64, 64, 64, 2, 4), (128, 64, 64, 4, 2)]);
    }
    if matches!(ctx.mode, TuneMode::Exhaustive) {
        tiles.extend([(64, 96, 64, 4, 2), (128, 128, 64, 4, 4)]);
    }
    let base_tile = (
        cfg.ops.quant_tc_bm,
        cfg.ops.quant_tc_bn,
        cfg.ops.quant_tc_bk,
        cfg.ops.quant_tc_warps_m,
        cfg.ops.quant_tc_warps_n,
    );
    if !tiles.contains(&base_tile) {
        tiles.insert(0, base_tile);
    }

    let (warmup, iters) = ctx.mode.warmup_iters();
    let mut base_ms = None;
    let mut best_ms = f64::INFINITY;
    let mut best_tile = base_tile;

    for tile in tiles {
        let mut cand = cfg.clone();
        if key_selected(ctx, "ops.quant_tc_bm") {
            cand.ops.quant_tc_bm = tile.0;
        }
        if key_selected(ctx, "ops.quant_tc_bn") {
            cand.ops.quant_tc_bn = tile.1;
        }
        if key_selected(ctx, "ops.quant_tc_bk") {
            cand.ops.quant_tc_bk = tile.2;
        }
        if key_selected(ctx, "ops.quant_tc_warps_m") {
            cand.ops.quant_tc_warps_m = tile.3;
        }
        if key_selected(ctx, "ops.quant_tc_warps_n") {
            cand.ops.quant_tc_warps_n = tile.4;
        }
        if cand.validate().is_err() {
            continue;
        }
        install_tuning(cand)?;
        linear_quant_tiled_tc(
            &ctx.gpu.cache,
            &ctx.gpu.ctx,
            &ctx.gpu.stream,
            d_vx.as_device_ptr(),
            d_vw.as_device_ptr(),
            &vgeom,
            vm,
            d_vy.as_device_ptr(),
            false,
            LinearOutDType::F32,
        )?;
        ctx.gpu.stream.synchronize()?;
        let got = read_f32_device(&d_vy, vm * vn)?;
        if verify_close(tuner_id, &ref_vals, &got, 0.25, 1e-2).is_err() {
            continue;
        }

        let stats = time_gpu_ms(&ctx.gpu.ctx, &ctx.gpu.stream, warmup, iters, || {
            linear_quant_tiled_tc(
                &ctx.gpu.cache,
                &ctx.gpu.ctx,
                &ctx.gpu.stream,
                d_x.as_device_ptr(),
                d_w.as_device_ptr(),
                &geom,
                m,
                d_y.as_device_ptr(),
                false,
                LinearOutDType::F32,
            )?;
            Ok(())
        })?;
        if tile == base_tile {
            base_ms = Some(stats.median);
        }
        if stats.median < best_ms {
            best_ms = stats.median;
            best_tile = tile;
        }
    }
    if !best_ms.is_finite() {
        return Err(crate::types::AutotuneError::VerificationFailed {
            tuner_id: tuner_id.to_owned(),
            reason: "no quantized Tensor Core tile candidate passed accuracy check".to_owned(),
        });
    }

    if key_selected(ctx, "ops.quant_tc_bm") {
        cfg.ops.quant_tc_bm = best_tile.0;
    }
    if key_selected(ctx, "ops.quant_tc_bn") {
        cfg.ops.quant_tc_bn = best_tile.1;
    }
    if key_selected(ctx, "ops.quant_tc_bk") {
        cfg.ops.quant_tc_bk = best_tile.2;
    }
    if key_selected(ctx, "ops.quant_tc_warps_m") {
        cfg.ops.quant_tc_warps_m = best_tile.3;
    }
    if key_selected(ctx, "ops.quant_tc_warps_n") {
        cfg.ops.quant_tc_warps_n = best_tile.4;
    }
    install_tuning(cfg.clone())?;
    let base = base_ms.unwrap_or(best_ms);
    Ok(TunerMeasurement {
        tuner_id: tuner_id.to_owned(),
        domain: "ops".to_owned(),
        keys: keys_for_tuner(tuner_id),
        metric_unit: "ms".to_owned(),
        baseline_score: base,
        tuned_score: best_ms,
        speedup: (base / best_ms.max(1e-9)).max(0.0),
        verified_accurate: true,
        notes: format!(
            "tile={}x{}x{} warps={}x{}",
            best_tile.0, best_tile.1, best_tile.2, best_tile.3, best_tile.4
        ),
    })
}
