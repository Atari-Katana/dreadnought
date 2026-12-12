//! Empirical CUDA block-width & scratch alignment tuners for `ops.kernels`
//! (Part 2: linear_attn + GDN bounds, mixer projections/alignment, MoE, stream_mix).

use infernix_core::cuda::DeviceBuffer;
use infernix_core::tuning::{TuningConfig, install_tuning};
use infernix_core::weight::{QType, QuantLayout, weight_geometry};
use infernix_ops::linear_attention::{causal_conv1d_silu_bf16, gated_delta_rule_f32};
use infernix_ops::mixer_proj::{
    attn_input_proj, hyper_connection_mix, hyper_connection_mix_scratch_bytes,
};
use infernix_ops::moe_sampling::{moe_router_topk_f32, moe_weighted_combine_bf16};
use infernix_ops::stream_mix::gated_blend_bf16;

use crate::stats::{make_bf16_bytes, make_f32_bytes, time_gpu_ms};
use crate::tuner_ops_kernels::sweep_block;
use crate::types::{AutotuneError, AutotuneResult, TuneMode, TunerContext, key_selected};

pub(crate) fn tune_ops_kernels_ext(
    ctx: &TunerContext,
    cfg: &mut TuningConfig,
    widths: &[u32],
) -> AutotuneResult<(f64, f64)> {
    let mut base_sum = 0.0f64;
    let mut best_sum = 0.0f64;

    let (best_la, b_la, t_la, g_min, g_max, b_gdn, t_gdn) =
        tune_linear_attn_and_gdn(ctx, cfg, widths)?;
    base_sum += b_la + b_gdn;
    best_sum += t_la + t_gdn;
    cfg.ops.linear_attn_block_threads = best_la;
    if key_selected(ctx, "ops.gdn_block_min") {
        cfg.ops.gdn_block_min = g_min;
    }
    if key_selected(ctx, "ops.gdn_block_max") {
        cfg.ops.gdn_block_max = g_max;
    }

    let (best_mix, align, b_mx, t_mx) = tune_mixer_family(ctx, cfg, widths)?;
    base_sum += b_mx;
    best_sum += t_mx;
    cfg.ops.mixer_block_threads = best_mix;
    if key_selected(ctx, "ops.mixer_scratch_alignment") {
        cfg.ops.mixer_scratch_alignment = align;
    }

    let (best_moe, b_moe, t_moe) = tune_moe_family(ctx, cfg, widths)?;
    base_sum += b_moe;
    best_sum += t_moe;
    cfg.ops.moe_block_threads = best_moe;

    let (best_sm, b_sm, t_sm) = tune_stream_mix_family(ctx, cfg, widths)?;
    base_sum += b_sm;
    best_sum += t_sm;
    cfg.ops.stream_mix_block_threads = best_sm;

    Ok((base_sum, best_sum))
}

fn tune_linear_attn_and_gdn(
    ctx: &TunerContext,
    cfg: &TuningConfig,
    widths: &[u32],
) -> AutotuneResult<(u32, f64, f64, u32, u32, f64, f64)> {
    let (ch, tok) = (1024usize, 32usize);
    let x_b = make_bf16_bytes(tok * ch, 0.04, 13);
    let w_b = make_bf16_bytes(4 * ch, 0.05, 17);
    let st_b = make_bf16_bytes(3 * ch, 0.02, 19);
    let mut d_x = DeviceBuffer::alloc(&ctx.gpu.ctx, x_b.len())?;
    let mut d_w = DeviceBuffer::alloc(&ctx.gpu.ctx, w_b.len())?;
    let mut d_si = DeviceBuffer::alloc(&ctx.gpu.ctx, st_b.len())?;
    let d_so = DeviceBuffer::alloc(&ctx.gpu.ctx, st_b.len())?;
    let d_o = DeviceBuffer::alloc(&ctx.gpu.ctx, x_b.len())?;
    d_x.copy_from_host(&x_b)?;
    d_w.copy_from_host(&w_b)?;
    d_si.copy_from_host(&st_b)?;

    let (best_la, b_la, t_la) = sweep_block(
        ctx,
        cfg,
        "ops.linear_attn_block_threads",
        cfg.ops.linear_attn_block_threads,
        widths,
        |o, w| o.linear_attn_block_threads = w,
        || {
            causal_conv1d_silu_bf16(
                &ctx.gpu.cache,
                &ctx.gpu.ctx,
                &ctx.gpu.stream,
                d_x.as_device_ptr(),
                d_w.as_device_ptr(),
                d_si.as_device_ptr(),
                d_so.as_device_ptr(),
                d_o.as_device_ptr(),
                ch,
                tok,
            )?;
            Ok(())
        },
    )?;

    // Sweep GDN recurrence block clamp across {64, 128, 256} for d_v=128.
    let (heads, gtok, dk, dv) = (8usize, 16usize, 128usize, 128usize);
    let qkv_f = make_f32_bytes(heads * gtok * dk, 0.05, 7);
    let gb_f = make_f32_bytes(heads * gtok, 0.03, 11);
    let mut d_gq = DeviceBuffer::alloc(&ctx.gpu.ctx, qkv_f.len())?;
    let mut d_gk = DeviceBuffer::alloc(&ctx.gpu.ctx, qkv_f.len())?;
    let mut d_gv = DeviceBuffer::alloc(&ctx.gpu.ctx, qkv_f.len())?;
    let mut d_gg = DeviceBuffer::alloc(&ctx.gpu.ctx, gb_f.len())?;
    let mut d_gb = DeviceBuffer::alloc(&ctx.gpu.ctx, gb_f.len())?;
    let mut d_gst = DeviceBuffer::alloc(&ctx.gpu.ctx, heads * dk * dv * 4)?;
    let d_go = DeviceBuffer::alloc(&ctx.gpu.ctx, qkv_f.len())?;
    d_gq.copy_from_host(&qkv_f)?;
    d_gk.copy_from_host(&qkv_f)?;
    d_gv.copy_from_host(&qkv_f)?;
    d_gg.copy_from_host(&gb_f)?;
    d_gb.copy_from_host(&gb_f)?;
    d_gst.memset_zero_async(&ctx.gpu.stream)?;

    let (warmup, iters) = ctx.mode.warmup_iters();
    let tune_gdn = key_selected(ctx, "ops.gdn_block_min") || key_selected(ctx, "ops.gdn_block_max");
    let gdn_widths: &[u32] = if tune_gdn {
        &[64, 128, 256]
    } else {
        &[cfg.ops.gdn_block_min.clamp(32, 512)]
    };
    let mut best_gdn_w = cfg.ops.gdn_block_min.clamp(32, 512);
    let mut best_gdn_ms = f64::INFINITY;
    let mut base_gdn_ms = None;
    for &gw in gdn_widths {
        let mut cand = cfg.clone();
        cand.ops.gdn_block_min = gw;
        cand.ops.gdn_block_max = gw.max(cand.ops.gdn_block_min);
        install_tuning(cand)?;
        let ms = time_gpu_ms(&ctx.gpu.ctx, &ctx.gpu.stream, warmup, iters, || {
            gated_delta_rule_f32(
                &ctx.gpu.cache,
                &ctx.gpu.ctx,
                &ctx.gpu.stream,
                d_gq.as_device_ptr(),
                d_gk.as_device_ptr(),
                d_gv.as_device_ptr(),
                d_gg.as_device_ptr(),
                d_gb.as_device_ptr(),
                d_gst.as_device_ptr(),
                d_go.as_device_ptr(),
                heads,
                gtok,
                dk,
                dv,
            )?;
            Ok(())
        })?
        .median;
        if gw == cfg.ops.gdn_block_min || gw == 128 {
            base_gdn_ms = Some(ms);
        }
        if ms < best_gdn_ms {
            best_gdn_ms = ms;
            best_gdn_w = gw;
        }
    }
    if !best_gdn_ms.is_finite() {
        return Err(AutotuneError::VerificationFailed {
            tuner_id: "ops.kernels".to_owned(),
            reason: "no GDN block candidate succeeded".to_owned(),
        });
    }
    let g_min = if key_selected(ctx, "ops.gdn_block_min") && key_selected(ctx, "ops.gdn_block_max")
    {
        best_gdn_w
    } else if key_selected(ctx, "ops.gdn_block_min") {
        best_gdn_w.min(cfg.ops.gdn_block_max)
    } else {
        cfg.ops.gdn_block_min
    };
    let g_max = if key_selected(ctx, "ops.gdn_block_max") {
        best_gdn_w.max(g_min)
    } else {
        cfg.ops.gdn_block_max.max(g_min)
    };
    let base_gdn = base_gdn_ms.unwrap_or(best_gdn_ms);
    Ok((best_la, b_la, t_la, g_min, g_max, base_gdn, best_gdn_ms))
}

fn tune_mixer_family(
    ctx: &TunerContext,
    cfg: &TuningConfig,
    widths: &[u32],
) -> AutotuneResult<(u32, usize, f64, f64)> {
    let (m, qr, kr, vr, k) = (8usize, 512usize, 256usize, 256usize, 1024usize);
    let n_tot = qr + kr + vr;
    let x_b = make_bf16_bytes(m * k, 0.04, 13);
    let w_b = make_bf16_bytes(n_tot * k, 0.03, 17);
    let mut d_x = DeviceBuffer::alloc(&ctx.gpu.ctx, x_b.len())?;
    let mut d_w = DeviceBuffer::alloc(&ctx.gpu.ctx, w_b.len())?;
    let d_q = DeviceBuffer::alloc(&ctx.gpu.ctx, m * qr * 2)?;
    let d_k = DeviceBuffer::alloc(&ctx.gpu.ctx, m * kr * 2)?;
    let d_v = DeviceBuffer::alloc(&ctx.gpu.ctx, m * vr * 2)?;
    d_x.copy_from_host(&x_b)?;
    d_w.copy_from_host(&w_b)?;
    let geom = weight_geometry(
        QType::Bf16,
        QuantLayout::Contiguous,
        &[n_tot as u64, k as u64],
    )?;

    let (best_mix, b_mx, t_mx) = sweep_block(
        ctx,
        cfg,
        "ops.mixer_block_threads",
        cfg.ops.mixer_block_threads,
        widths,
        |o, w| o.mixer_block_threads = w,
        || {
            attn_input_proj(
                &ctx.gpu.cache,
                &ctx.gpu.ctx,
                &ctx.gpu.stream,
                d_x.as_device_ptr(),
                d_w.as_device_ptr(),
                &geom,
                d_q.as_device_ptr(),
                d_k.as_device_ptr(),
                0,
                d_v.as_device_ptr(),
                m,
                qr,
                kr,
                0,
                vr,
            )?;
            Ok(())
        },
    )?;

    // Empirically sweep `ops.mixer_scratch_alignment` using `hyper_connection_mix`.
    let align_cands: &[usize] = if !key_selected(ctx, "ops.mixer_scratch_alignment") {
        &[cfg.ops.mixer_scratch_alignment]
    } else if matches!(ctx.mode, TuneMode::Quick) {
        &[128, 256]
    } else {
        &[64, 128, 256, 512]
    };
    let (htok, streams, rank, hdim) = (32usize, 2usize, 16usize, 256usize);
    let sh = streams * hdim;
    let hc_in = make_bf16_bytes(htok * sh, 0.04, 23);
    let hc_nw = make_bf16_bytes(sh, 1.0, 29);
    let hc_dw = make_bf16_bytes(rank * sh, 0.03, 31);
    let hc_uw = make_bf16_bytes(sh * rank, 0.03, 37);
    let mut d_hc_in = DeviceBuffer::alloc(&ctx.gpu.ctx, hc_in.len())?;
    let mut d_hc_nw = DeviceBuffer::alloc(&ctx.gpu.ctx, hc_nw.len())?;
    let mut d_hc_dw = DeviceBuffer::alloc(&ctx.gpu.ctx, hc_dw.len())?;
    let mut d_hc_uw = DeviceBuffer::alloc(&ctx.gpu.ctx, hc_uw.len())?;
    let d_hc_out = DeviceBuffer::alloc(&ctx.gpu.ctx, hc_in.len())?;
    d_hc_in.copy_from_host(&hc_in)?;
    d_hc_nw.copy_from_host(&hc_nw)?;
    d_hc_dw.copy_from_host(&hc_dw)?;
    d_hc_uw.copy_from_host(&hc_uw)?;
    let down_g = weight_geometry(
        QType::Bf16,
        QuantLayout::Contiguous,
        &[rank as u64, sh as u64],
    )?;
    let up_g = weight_geometry(
        QType::Bf16,
        QuantLayout::Contiguous,
        &[sh as u64, rank as u64],
    )?;

    let (warmup, iters) = ctx.mode.warmup_iters();
    let mut best_align = cfg.ops.mixer_scratch_alignment;
    let mut best_hc_ms = f64::INFINITY;
    let mut base_hc_ms = None;
    for &al in align_cands {
        let mut cand = cfg.clone();
        cand.ops.mixer_block_threads = best_mix;
        cand.ops.mixer_scratch_alignment = al;
        install_tuning(cand)?;
        let scratch_sz = hyper_connection_mix_scratch_bytes(htok, streams, rank, hdim, false)?;
        let d_scratch = DeviceBuffer::alloc(&ctx.gpu.ctx, scratch_sz)?;
        let ms = time_gpu_ms(&ctx.gpu.ctx, &ctx.gpu.stream, warmup, iters, || {
            hyper_connection_mix(
                &ctx.gpu.cache,
                &ctx.gpu.ctx,
                &ctx.gpu.stream,
                d_hc_in.as_device_ptr(),
                d_hc_nw.as_device_ptr(),
                d_hc_dw.as_device_ptr(),
                &down_g,
                d_hc_uw.as_device_ptr(),
                &up_g,
                htok,
                streams,
                rank,
                hdim,
                1e-6,
                d_hc_out.as_device_ptr(),
                None,
                d_scratch.as_device_ptr(),
            )?;
            Ok(())
        })?
        .median;
        if al == cfg.ops.mixer_scratch_alignment {
            base_hc_ms = Some(ms);
        }
        if ms < best_hc_ms {
            best_hc_ms = ms;
            best_align = al;
        }
    }
    if !best_hc_ms.is_finite() {
        return Err(AutotuneError::VerificationFailed {
            tuner_id: "ops.kernels".to_owned(),
            reason: "no mixer alignment candidate succeeded".to_owned(),
        });
    }
    install_tuning(cfg.clone())?;
    Ok((
        best_mix,
        best_align,
        b_mx + base_hc_ms.unwrap_or(best_hc_ms),
        t_mx + best_hc_ms,
    ))
}

fn tune_moe_family(
    ctx: &TunerContext,
    cfg: &TuningConfig,
    widths: &[u32],
) -> AutotuneResult<(u32, f64, f64)> {
    let (tok, exp, topk, hd) = (64usize, 128usize, 8usize, 1024usize);
    let lg_f = make_f32_bytes(tok * exp, 0.1, 7);
    let eo_b = make_bf16_bytes(tok * topk * hd, 0.04, 13);
    let mut d_lg = DeviceBuffer::alloc(&ctx.gpu.ctx, lg_f.len())?;
    let mut d_eo = DeviceBuffer::alloc(&ctx.gpu.ctx, eo_b.len())?;
    let d_ids = DeviceBuffer::alloc(&ctx.gpu.ctx, tok * topk * 4)?;
    let d_ew = DeviceBuffer::alloc(&ctx.gpu.ctx, tok * topk * 4)?;
    let d_out = DeviceBuffer::alloc(&ctx.gpu.ctx, tok * hd * 2)?;
    d_lg.copy_from_host(&lg_f)?;
    d_eo.copy_from_host(&eo_b)?;

    sweep_block(
        ctx,
        cfg,
        "ops.moe_block_threads",
        cfg.ops.moe_block_threads,
        widths,
        |o, w| o.moe_block_threads = w,
        || {
            moe_router_topk_f32(
                &ctx.gpu.cache,
                &ctx.gpu.ctx,
                &ctx.gpu.stream,
                d_lg.as_device_ptr(),
                None,
                d_ids.as_device_ptr(),
                d_ew.as_device_ptr(),
                tok,
                exp,
                topk,
                true,
                true,
            )?;
            moe_weighted_combine_bf16(
                &ctx.gpu.cache,
                &ctx.gpu.ctx,
                &ctx.gpu.stream,
                d_eo.as_device_ptr(),
                d_ew.as_device_ptr(),
                d_out.as_device_ptr(),
                tok,
                topk,
                hd,
            )?;
            Ok(())
        },
    )
}

fn tune_stream_mix_family(
    ctx: &TunerContext,
    cfg: &TuningConfig,
    widths: &[u32],
) -> AutotuneResult<(u32, f64, f64)> {
    let n = 128 * 2048usize;
    let b = make_bf16_bytes(n, 0.04, 5);
    let mut d_x = DeviceBuffer::alloc(&ctx.gpu.ctx, b.len())?;
    let mut d_m = DeviceBuffer::alloc(&ctx.gpu.ctx, b.len())?;
    let mut d_f = DeviceBuffer::alloc(&ctx.gpu.ctx, b.len())?;
    let mut d_g = DeviceBuffer::alloc(&ctx.gpu.ctx, b.len())?;
    let d_o = DeviceBuffer::alloc(&ctx.gpu.ctx, b.len())?;
    d_x.copy_from_host(&b)?;
    d_m.copy_from_host(&b)?;
    d_f.copy_from_host(&b)?;
    d_g.copy_from_host(&b)?;

    sweep_block(
        ctx,
        cfg,
        "ops.stream_mix_block_threads",
        cfg.ops.stream_mix_block_threads,
        widths,
        |o, w| o.stream_mix_block_threads = w,
        || {
            gated_blend_bf16(
                &ctx.gpu.cache,
                &ctx.gpu.ctx,
                &ctx.gpu.stream,
                d_x.as_device_ptr(),
                d_m.as_device_ptr(),
                d_f.as_device_ptr(),
                d_g.as_device_ptr(),
                d_o.as_device_ptr(),
                n,
            )?;
            Ok(())
        },
    )
}
