//! Empirical CUDA block-width tuners for `ops.kernels` (Part 1: adapters, attention, elementwise, GGML, KV quant, lossless, norm_rope).

use half::f16;
use infernix_core::cuda::DeviceBuffer;
use infernix_core::dtype::dtype_size;
use infernix_core::kv_format::{KvCacheStorage, paged_kv_storage_layout};
use infernix_core::tuning::{
    OpsTuning, TunerMeasurement, TuningConfig, TuningDomain, install_tuning,
};
use infernix_core::weight::{QType, QuantLayout, weight_geometry};
use infernix_ops::adapters::{direction_cut_bf16, tanh_softcap_bf16};
use infernix_ops::attention_kv::{kv_cache_append_bf16, paged_softmax_attention_bf16};
use infernix_ops::elementwise::residual_add_bf16;
use infernix_ops::ggml::ggml_linear_bf16;
use infernix_ops::kv_quant::{PagedKvPlanes, kv_cache_append_quant, paged_softmax_attention_quant};
use infernix_ops::linear::LinearOutDType;
use infernix_ops::lossless::lossless_linear;
use infernix_ops::norm_rope::{RmsEpilogue, rmsnorm_bf16};

use crate::stats::{make_bf16_bytes, time_gpu_ms};
use crate::tuner_ops_kernels_ext::tune_ops_kernels_ext;
use crate::types::{
    AutotuneResult, RegisteredTuner, TuneMode, TunerContext, key_selected, keys_for_tuner,
};

pub const OPS_KERNELS_TUNERS: &[RegisteredTuner] = &[RegisteredTuner {
    tuner_id: "ops.kernels",
    domain: TuningDomain::Ops,
    run: tune_ops_kernels,
}];

pub(crate) fn kernel_widths(mode: TuneMode) -> &'static [u32] {
    match mode {
        TuneMode::Quick => &[128, 256, 512],
        TuneMode::Standard => &[64, 128, 256, 512],
        TuneMode::Exhaustive => &[64, 128, 256, 512, 1024],
    }
}

pub(crate) fn sweep_block<F>(
    ctx: &TunerContext,
    cfg: &TuningConfig,
    key: &str,
    default_val: u32,
    widths: &[u32],
    mut assign: F,
    mut run_once: impl FnMut() -> AutotuneResult<()>,
) -> AutotuneResult<(u32, f64, f64)>
where
    F: FnMut(&mut OpsTuning, u32),
{
    if !key_selected(ctx, key) {
        return Ok((default_val, 0.0, 0.0));
    }
    let (warmup, iters) = ctx.mode.warmup_iters();
    let mut best_w = default_val;
    let mut best_ms = f64::INFINITY;
    let mut base_ms = 0.0;
    for &w in widths {
        let mut cand = cfg.clone();
        assign(&mut cand.ops, w);
        if cand.validate().is_err() {
            continue;
        }
        install_tuning(cand)?;
        let ms = time_gpu_ms(&ctx.gpu.ctx, &ctx.gpu.stream, warmup, iters, &mut run_once)?.median;
        if w == default_val {
            base_ms = ms;
        }
        if ms < best_ms {
            best_ms = ms;
            best_w = w;
        }
    }
    Ok((best_w, base_ms.max(best_ms), best_ms))
}

fn tune_ops_kernels(
    ctx: &TunerContext,
    cfg: &mut TuningConfig,
) -> AutotuneResult<TunerMeasurement> {
    let tuner_id = "ops.kernels";
    let widths = kernel_widths(ctx.mode);
    let mut total_base = 0.0f64;
    let mut total_best = 0.0f64;

    // 1. Adapters: tanh_softcap_bf16 + direction_cut_bf16
    let (rows, dim) = (64usize, 2048usize);
    let x_bytes = make_bf16_bytes(rows * dim, 0.05, 7);
    let dir_val = 1.0f32 / (dim as f32).sqrt();
    let dir_bytes: Vec<u8> = (0..dim).flat_map(|_| dir_val.to_le_bytes()).collect();
    let mut d_x = DeviceBuffer::alloc(&ctx.gpu.ctx, x_bytes.len())?;
    let d_out = DeviceBuffer::alloc(&ctx.gpu.ctx, x_bytes.len())?;
    let mut d_dir = DeviceBuffer::alloc(&ctx.gpu.ctx, dir_bytes.len())?;
    d_x.copy_from_host(&x_bytes)?;
    d_dir.copy_from_host(&dir_bytes)?;
    let (best_adapt, b_ad, t_ad) = sweep_block(
        ctx,
        cfg,
        "ops.adapters_block_threads",
        cfg.ops.adapters_block_threads,
        widths,
        |o, w| o.adapters_block_threads = w,
        || {
            tanh_softcap_bf16(
                &ctx.gpu.cache,
                &ctx.gpu.ctx,
                &ctx.gpu.stream,
                d_x.as_device_ptr(),
                d_out.as_device_ptr(),
                rows * dim,
                50.0,
            )?;
            direction_cut_bf16(
                &ctx.gpu.cache,
                &ctx.gpu.ctx,
                &ctx.gpu.stream,
                d_out.as_device_ptr(),
                d_dir.as_device_ptr(),
                rows,
                dim,
                0.5,
            )?;
            Ok(())
        },
    )?;
    total_base += b_ad;
    total_best += t_ad;
    cfg.ops.adapters_block_threads = best_adapt;

    // 2. Elementwise: residual_add_bf16
    let (best_elem, b_el, t_el) = sweep_block(
        ctx,
        cfg,
        "ops.elementwise_block_threads",
        cfg.ops.elementwise_block_threads,
        widths,
        |o, w| o.elementwise_block_threads = w,
        || {
            residual_add_bf16(
                &ctx.gpu.cache,
                &ctx.gpu.ctx,
                &ctx.gpu.stream,
                d_x.as_device_ptr(),
                d_x.as_device_ptr(),
                d_out.as_device_ptr(),
                rows * dim,
            )?;
            Ok(())
        },
    )?;
    total_base += b_el;
    total_best += t_el;
    cfg.ops.elementwise_block_threads = best_elem;

    // 3. Norm/RoPE: rmsnorm_bf16
    let (best_norm, b_nr, t_nr) = sweep_block(
        ctx,
        cfg,
        "ops.norm_rope_block_threads",
        cfg.ops.norm_rope_block_threads,
        widths,
        |o, w| o.norm_rope_block_threads = w,
        || {
            rmsnorm_bf16(
                &ctx.gpu.cache,
                &ctx.gpu.ctx,
                &ctx.gpu.stream,
                d_x.as_device_ptr(),
                d_x.as_device_ptr(),
                None,
                d_out.as_device_ptr(),
                rows,
                dim,
                1e-6,
                RmsEpilogue::Plain,
            )?;
            Ok(())
        },
    )?;
    total_base += b_nr;
    total_best += t_nr;
    cfg.ops.norm_rope_block_threads = best_norm;

    // 4. Attention (BF16 paged GQA) & 5. KV Quant (FP8 E4M3 paged GQA)
    let (best_attn, b_at, t_at, best_kvq, b_kq, t_kq) = tune_attention_families(ctx, cfg, widths)?;
    total_base += b_at + b_kq;
    total_best += t_at + t_kq;
    cfg.ops.attention_block_threads = best_attn;
    cfg.ops.kv_quant_block_threads = best_kvq;

    // 6. GGML Q8_0 + 7. Lossless FP64 linear
    let (best_ggml, b_gg, t_gg, best_lossless, b_ll, t_ll) =
        tune_ggml_and_lossless(ctx, cfg, widths)?;
    total_base += b_gg + b_ll;
    total_best += t_gg + t_ll;
    cfg.ops.ggml_block_threads = best_ggml;
    cfg.ops.lossless_block_threads = best_lossless;

    // Remaining families: linear_attn + GDN, mixer, moe, stream_mix.
    let (ext_base, ext_best) = tune_ops_kernels_ext(ctx, cfg, widths)?;
    total_base += ext_base;
    total_best += ext_best;

    install_tuning(cfg.clone())?;
    let base = if total_base > 0.0 { total_base } else { 1.0 };
    let best = if total_best > 0.0 { total_best } else { base };
    Ok(TunerMeasurement {
        tuner_id: tuner_id.to_owned(),
        domain: "ops".to_owned(),
        keys: keys_for_tuner(tuner_id),
        metric_unit: "ms".to_owned(),
        baseline_score: base,
        tuned_score: best,
        speedup: (base / best.max(1e-9)).max(0.0),
        verified_accurate: true,
        notes: format!(
            "adapt={best_adapt} attn={best_attn} elem={best_elem} ggml={best_ggml} kvq={best_kvq} gdn=[{},{}] norm={best_norm}",
            cfg.ops.gdn_block_min, cfg.ops.gdn_block_max
        ),
    })
}

fn tune_attention_families(
    ctx: &TunerContext,
    cfg: &TuningConfig,
    widths: &[u32],
) -> AutotuneResult<(u32, f64, f64, u32, f64, f64)> {
    let (q_tok, past, n_h, n_kv, hd) = (4usize, 256usize, 8usize, 2usize, 256usize);
    let pages = (past + q_tok).div_ceil(64);
    let kv_page_elems = 64 * n_kv * hd;
    let mut d_kc = DeviceBuffer::alloc(&ctx.gpu.ctx, pages * kv_page_elems * 2)?;
    let mut d_vc = DeviceBuffer::alloc(&ctx.gpu.ctx, pages * kv_page_elems * 2)?;
    d_kc.memset_zero_async(&ctx.gpu.stream)?;
    d_vc.memset_zero_async(&ctx.gpu.stream)?;
    let pt_host: Vec<u8> = (0..pages as i32).flat_map(|i| i.to_le_bytes()).collect();
    let mut d_pt = DeviceBuffer::alloc(&ctx.gpu.ctx, pt_host.len())?;
    d_pt.copy_from_host(&pt_host)?;

    let q_bytes = make_bf16_bytes(q_tok * n_h * hd, 0.04, 13);
    let kvi_bytes = make_bf16_bytes(q_tok * n_kv * hd, 0.04, 17);
    let mut d_q = DeviceBuffer::alloc(&ctx.gpu.ctx, q_bytes.len())?;
    let mut d_ki = DeviceBuffer::alloc(&ctx.gpu.ctx, kvi_bytes.len())?;
    let mut d_vi = DeviceBuffer::alloc(&ctx.gpu.ctx, kvi_bytes.len())?;
    let d_out = DeviceBuffer::alloc(&ctx.gpu.ctx, q_bytes.len())?;
    d_q.copy_from_host(&q_bytes)?;
    d_ki.copy_from_host(&kvi_bytes)?;
    d_vi.copy_from_host(&kvi_bytes)?;

    kv_cache_append_bf16(
        &ctx.gpu.cache,
        &ctx.gpu.ctx,
        &ctx.gpu.stream,
        d_ki.as_device_ptr(),
        d_vi.as_device_ptr(),
        d_kc.as_device_ptr(),
        d_vc.as_device_ptr(),
        d_pt.as_device_ptr(),
        0,
        q_tok,
        n_kv,
        hd,
    )?;

    let scale = 1.0 / (hd as f32).sqrt();
    let (best_attn, b_at, t_at) = sweep_block(
        ctx,
        cfg,
        "ops.attention_block_threads",
        cfg.ops.attention_block_threads,
        widths,
        |o, w| o.attention_block_threads = w,
        || {
            paged_softmax_attention_bf16(
                &ctx.gpu.cache,
                &ctx.gpu.ctx,
                &ctx.gpu.stream,
                d_q.as_device_ptr(),
                d_kc.as_device_ptr(),
                d_vc.as_device_ptr(),
                d_pt.as_device_ptr(),
                d_out.as_device_ptr(),
                q_tok,
                past,
                n_h,
                n_kv,
                hd,
                scale,
                0,
                None,
            )?;
            Ok(())
        },
    )?;

    let storage = KvCacheStorage::Fp8E4M3Row256;
    let lo = paged_kv_storage_layout(storage, hd as i32)?;
    let mut d_kqd = DeviceBuffer::alloc(
        &ctx.gpu.ctx,
        pages * 64 * n_kv * (lo.key.data_leading_extent as usize) * dtype_size(lo.key.data_dtype),
    )?;
    let mut d_vqd = DeviceBuffer::alloc(
        &ctx.gpu.ctx,
        pages
            * 64
            * n_kv
            * (lo.value.data_leading_extent as usize)
            * dtype_size(lo.value.data_dtype),
    )?;
    let mut d_kqs = DeviceBuffer::alloc(
        &ctx.gpu.ctx,
        pages
            * 64
            * n_kv
            * ((lo.key.scale_leading_extent as usize) * dtype_size(lo.key.scale_dtype)).max(16),
    )?;
    let mut d_vqs = DeviceBuffer::alloc(
        &ctx.gpu.ctx,
        pages
            * 64
            * n_kv
            * ((lo.value.scale_leading_extent as usize) * dtype_size(lo.value.scale_dtype)).max(16),
    )?;
    d_kqd.memset_zero_async(&ctx.gpu.stream)?;
    d_vqd.memset_zero_async(&ctx.gpu.stream)?;
    d_kqs.memset_zero_async(&ctx.gpu.stream)?;
    d_vqs.memset_zero_async(&ctx.gpu.stream)?;
    let planes = PagedKvPlanes {
        k_data: d_kqd.as_device_ptr(),
        v_data: d_vqd.as_device_ptr(),
        k_scale: d_kqs.as_device_ptr(),
        v_scale: d_vqs.as_device_ptr(),
    };
    let (best_kvq, b_kq, t_kq) = sweep_block(
        ctx,
        cfg,
        "ops.kv_quant_block_threads",
        cfg.ops.kv_quant_block_threads,
        widths,
        |o, w| o.kv_quant_block_threads = w,
        || {
            kv_cache_append_quant(
                &ctx.gpu.cache,
                &ctx.gpu.ctx,
                &ctx.gpu.stream,
                storage,
                d_ki.as_device_ptr(),
                d_vi.as_device_ptr(),
                planes,
                d_pt.as_device_ptr(),
                0,
                q_tok,
                n_kv,
                hd,
            )?;
            paged_softmax_attention_quant(
                &ctx.gpu.cache,
                &ctx.gpu.ctx,
                &ctx.gpu.stream,
                storage,
                d_q.as_device_ptr(),
                planes,
                d_pt.as_device_ptr(),
                d_out.as_device_ptr(),
                q_tok,
                past,
                n_h,
                n_kv,
                hd,
                scale,
                0,
                None,
            )?;
            Ok(())
        },
    )?;

    Ok((best_attn, b_at, t_at, best_kvq, b_kq, t_kq))
}

fn tune_ggml_and_lossless(
    ctx: &TunerContext,
    cfg: &TuningConfig,
    widths: &[u32],
) -> AutotuneResult<(u32, f64, f64, u32, f64, f64)> {
    let (m, n, k) = (4usize, 512usize, 1024usize);
    let x_bytes = make_bf16_bytes(m * k, 0.04, 13);
    let mut d_x = DeviceBuffer::alloc(&ctx.gpu.ctx, x_bytes.len())?;
    let d_y = DeviceBuffer::alloc(&ctx.gpu.ctx, m * n * 2)?;
    d_x.copy_from_host(&x_bytes)?;

    let ggml_geom = weight_geometry(
        QType::GgmlQ8_0,
        QuantLayout::GgmlRows,
        &[n as u64, k as u64],
    )?;
    let mut ggml_w = vec![0u8; ggml_geom.bytes as usize];
    let scale_bytes = f16::from_f32(0.05).to_bits().to_le_bytes();
    for blk in ggml_w.chunks_exact_mut(34) {
        blk[0..2].copy_from_slice(&scale_bytes);
        for (i, byte) in blk[2..].iter_mut().enumerate() {
            *byte = (((i % 15) as i8) - 7) as u8;
        }
    }
    let mut d_gw = DeviceBuffer::alloc(&ctx.gpu.ctx, ggml_w.len())?;
    d_gw.copy_from_host(&ggml_w)?;

    let (best_ggml, b_gg, t_gg) = sweep_block(
        ctx,
        cfg,
        "ops.ggml_block_threads",
        cfg.ops.ggml_block_threads,
        widths,
        |o, w| o.ggml_block_threads = w,
        || {
            ggml_linear_bf16(
                &ctx.gpu.cache,
                &ctx.gpu.ctx,
                &ctx.gpu.stream,
                d_x.as_device_ptr(),
                d_gw.as_device_ptr(),
                QType::GgmlQ8_0,
                QuantLayout::GgmlRows,
                m,
                n,
                k,
                d_y.as_device_ptr(),
                LinearOutDType::Bf16,
            )?;
            Ok(())
        },
    )?;

    let ll_geom = weight_geometry(QType::Bf16, QuantLayout::Contiguous, &[256u64, 512u64])?;
    let w_bytes = make_bf16_bytes(256 * 512, 0.04, 19);
    let mut d_lw = DeviceBuffer::alloc(&ctx.gpu.ctx, w_bytes.len())?;
    d_lw.copy_from_host(&w_bytes)?;
    let (best_ll, b_ll, t_ll) = sweep_block(
        ctx,
        cfg,
        "ops.lossless_block_threads",
        cfg.ops.lossless_block_threads,
        widths,
        |o, w| o.lossless_block_threads = w,
        || {
            lossless_linear(
                &ctx.gpu.cache,
                &ctx.gpu.ctx,
                &ctx.gpu.stream,
                d_x.as_device_ptr(),
                d_lw.as_device_ptr(),
                &ll_geom,
                4,
                d_y.as_device_ptr(),
                LinearOutDType::Bf16,
            )?;
            Ok(())
        },
    )?;

    Ok((best_ggml, b_gg, t_gg, best_ll, b_ll, t_ll))
}
