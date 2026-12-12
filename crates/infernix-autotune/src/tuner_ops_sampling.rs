//! Empirical CUDA GPU argmax & top-k/top-p sampling tuners (`ops.sampling`).

use infernix_core::cuda::DeviceBuffer;
use infernix_core::tuning::{TunerMeasurement, TuningConfig, TuningDomain, install_tuning};
use infernix_ops::moe_sampling::{argmax_f32, sample_logits_f32};

use crate::stats::time_gpu_ms;
use crate::tuner_ops_kernels::kernel_widths;
use crate::types::{
    AutotuneError, AutotuneResult, RegisteredTuner, TuneMode, TunerContext, key_selected,
    keys_for_tuner,
};

pub const OPS_SAMPLING_TUNERS: &[RegisteredTuner] = &[RegisteredTuner {
    tuner_id: "ops.sampling",
    domain: TuningDomain::Ops,
    run: tune_ops_sampling,
}];

fn read_i32(buf: &DeviceBuffer) -> AutotuneResult<i32> {
    let mut raw = [0u8; 4];
    buf.copy_to_host(&mut raw)?;
    Ok(i32::from_le_bytes(raw))
}

fn tune_ops_sampling(
    ctx: &TunerContext,
    cfg: &mut TuningConfig,
) -> AutotuneResult<TunerMeasurement> {
    let tuner_id = "ops.sampling";
    let vocab = 65_536usize;
    let peak_idx = 42_137usize;
    let mut logits = Vec::with_capacity(vocab);
    for i in 0..vocab {
        let base = -2.0f32 + (((i % 23) as f32) * 0.05);
        logits.push(base);
    }
    logits[peak_idx] = 12.5;
    logits[peak_idx - 1] = 11.2;
    logits[peak_idx + 1] = 10.9;
    let raw_logits: Vec<u8> = logits.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut d_logits = DeviceBuffer::alloc(&ctx.gpu.ctx, raw_logits.len())?;
    let d_tok = DeviceBuffer::alloc(&ctx.gpu.ctx, 4)?;
    d_logits.copy_from_host(&raw_logits)?;

    let widths = kernel_widths(ctx.mode);
    let (warmup, iters) = ctx.mode.warmup_iters();

    // 1. argmax_block_threads
    let mut best_argmax = cfg.ops.argmax_block_threads;
    let mut best_argmax_ms = f64::INFINITY;
    let mut base_argmax_ms = 0.0;
    for &w in widths {
        let mut cand = cfg.clone();
        if key_selected(ctx, "ops.argmax_block_threads") {
            cand.ops.argmax_block_threads = w;
        }
        install_tuning(cand)?;
        let ms = time_gpu_ms(&ctx.gpu.ctx, &ctx.gpu.stream, warmup, iters, || {
            argmax_f32(
                &ctx.gpu.cache,
                &ctx.gpu.ctx,
                &ctx.gpu.stream,
                d_logits.as_device_ptr(),
                d_tok.as_device_ptr(),
                vocab,
            )?;
            Ok(())
        })?
        .median;
        let got = read_i32(&d_tok)?;
        if got != peak_idx as i32 {
            return Err(AutotuneError::VerificationFailed {
                tuner_id: tuner_id.to_owned(),
                reason: format!("argmax_block_threads={w} returned token {got} != {peak_idx}"),
            });
        }
        if w == cfg.ops.argmax_block_threads {
            base_argmax_ms = ms;
        }
        if ms < best_argmax_ms {
            best_argmax_ms = ms;
            best_argmax = w;
        }
    }

    // 2. sample_block_threads + sample_topk_iters + sample_topp_iters
    let mut iter_choices: Vec<u32> = match ctx.mode {
        TuneMode::Quick => vec![20, 24],
        TuneMode::Standard | TuneMode::Exhaustive => vec![16, 20, 24],
    };
    if !iter_choices.contains(&cfg.ops.sample_topk_iters) {
        iter_choices.insert(0, cfg.ops.sample_topk_iters);
    }
    let baseline_sample = (
        cfg.ops.sample_block_threads,
        cfg.ops.sample_topk_iters,
        cfg.ops.sample_topp_iters,
    );
    let mut best_sample = baseline_sample;
    let mut best_sample_ms = f64::INFINITY;
    let mut base_sample_ms = None;

    for &w in widths {
        for &it in &iter_choices {
            let mut cand = cfg.clone();
            if key_selected(ctx, "ops.sample_block_threads") {
                cand.ops.sample_block_threads = w;
            }
            if key_selected(ctx, "ops.sample_topk_iters") {
                cand.ops.sample_topk_iters = it;
            }
            if key_selected(ctx, "ops.sample_topp_iters") {
                cand.ops.sample_topp_iters = it;
            }
            if cand.validate().is_err() {
                continue;
            }
            install_tuning(cand)?;
            let ms = time_gpu_ms(&ctx.gpu.ctx, &ctx.gpu.stream, warmup, iters, || {
                sample_logits_f32(
                    &ctx.gpu.cache,
                    &ctx.gpu.ctx,
                    &ctx.gpu.stream,
                    d_logits.as_device_ptr(),
                    d_tok.as_device_ptr(),
                    vocab,
                    0.8,
                    40,
                    0.95,
                    0.0,
                    12345,
                )?;
                Ok(())
            })?
            .median;
            let tok = read_i32(&d_tok)?;
            if !(tok == (peak_idx as i32 - 1)
                || tok == peak_idx as i32
                || tok == (peak_idx as i32 + 1))
            {
                continue;
            }
            if (w, it, it) == baseline_sample {
                base_sample_ms = Some(ms);
            }
            if ms < best_sample_ms {
                best_sample_ms = ms;
                best_sample = (w, it, it);
            }
        }
    }
    if !best_argmax_ms.is_finite() || !best_sample_ms.is_finite() {
        return Err(AutotuneError::VerificationFailed {
            tuner_id: tuner_id.to_owned(),
            reason: "no candidate passed argmax/sampling verification".to_owned(),
        });
    }

    if key_selected(ctx, "ops.argmax_block_threads") {
        cfg.ops.argmax_block_threads = best_argmax;
    }
    if key_selected(ctx, "ops.sample_block_threads") {
        cfg.ops.sample_block_threads = best_sample.0;
    }
    if key_selected(ctx, "ops.sample_topk_iters") {
        cfg.ops.sample_topk_iters = best_sample.1;
    }
    if key_selected(ctx, "ops.sample_topp_iters") {
        cfg.ops.sample_topp_iters = best_sample.2;
    }
    install_tuning(cfg.clone())?;
    let base = (base_argmax_ms.max(best_argmax_ms)) + base_sample_ms.unwrap_or(best_sample_ms);
    let tuned = best_argmax_ms + best_sample_ms;
    Ok(TunerMeasurement {
        tuner_id: tuner_id.to_owned(),
        domain: "ops".to_owned(),
        keys: keys_for_tuner(tuner_id),
        metric_unit: "ms".to_owned(),
        baseline_score: base,
        tuned_score: tuned,
        speedup: (base / tuned.max(1e-9)).max(0.0),
        verified_accurate: true,
        notes: format!(
            "argmax={best_argmax} sample={} topk_iters={} topp_iters={}",
            best_sample.0, best_sample.1, best_sample.2
        ),
    })
}
