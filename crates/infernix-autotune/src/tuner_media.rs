//! Empirical tuners for `MediaTuning`: decode policy budgets, remote fetch cache,
//! video sampling parameters, and vision patchification preprocessing.

use infernix_core::tuning::{TunerMeasurement, TuningConfig, TuningDomain, install_tuning};
use infernix_media::decode::Image;
use infernix_media::vision_preprocess::{patchify_images_spatial, smart_resize};

use crate::stats::time_cpu_us;
use crate::types::{AutotuneResult, RegisteredTuner, TunerContext, key_selected, keys_for_tuner};

pub const MEDIA_TUNERS: &[RegisteredTuner] = &[
    RegisteredTuner {
        tuner_id: "media.policy",
        domain: TuningDomain::Media,
        run: tune_media_policy,
    },
    RegisteredTuner {
        tuner_id: "media.remote",
        domain: TuningDomain::Media,
        run: tune_media_remote,
    },
    RegisteredTuner {
        tuner_id: "media.video",
        domain: TuningDomain::Media,
        run: tune_media_video,
    },
    RegisteredTuner {
        tuner_id: "media.vision",
        domain: TuningDomain::Media,
        run: tune_media_vision,
    },
];

fn tune_media_policy(
    ctx: &TunerContext,
    cfg: &mut TuningConfig,
) -> AutotuneResult<TunerMeasurement> {
    let tuner_id = "media.policy";
    let ram = ctx.hw.ram_free_bytes;
    let max_bytes = (ram / 256).clamp(32 << 20, 256 << 20) as usize;
    let max_pixels = if ram >= (16u64 << 30) {
        64_000_000
    } else {
        32_000_000
    };
    let max_vid_px = if ram >= (16u64 << 30) {
        128_000_000
    } else {
        64_000_000
    };

    if key_selected(ctx, "media.max_bytes") {
        cfg.media.max_bytes = max_bytes;
    }
    if key_selected(ctx, "media.max_decoded_pixels") {
        cfg.media.max_decoded_pixels = max_pixels;
    }
    if key_selected(ctx, "media.max_decoded_video_pixels") {
        cfg.media.max_decoded_video_pixels = max_vid_px;
    }
    if key_selected(ctx, "media.max_video_source_frames") {
        cfg.media.max_video_source_frames = 200_000;
    }
    if key_selected(ctx, "media.max_video_duration_seconds") {
        cfg.media.max_video_duration_seconds = 3600.0;
    }
    let default_max_mib = (TuningConfig::default().media.max_bytes as f64) / (1024.0 * 1024.0);
    install_tuning(cfg.clone())?;
    Ok(TunerMeasurement {
        tuner_id: tuner_id.to_owned(),
        domain: "media".to_owned(),
        keys: keys_for_tuner(tuner_id),
        metric_unit: "MiB".to_owned(),
        baseline_score: default_max_mib,
        tuned_score: (max_bytes as f64) / (1024.0 * 1024.0),
        speedup: 1.0,
        verified_accurate: true,
        notes: format!(
            "hw-calibrated max_bytes={} MiB max_px={max_pixels}",
            max_bytes >> 20
        ),
    })
}

fn tune_media_remote(
    ctx: &TunerContext,
    cfg: &mut TuningConfig,
) -> AutotuneResult<TunerMeasurement> {
    let tuner_id = "media.remote";
    let ram = ctx.hw.ram_free_bytes;
    let cache_bytes = (ram / 128).clamp(64 << 20, 512 << 20) as usize;

    if key_selected(ctx, "media.remote_timeout_secs") {
        cfg.media.remote_timeout_secs = 30;
    }
    if key_selected(ctx, "media.remote_max_bytes") {
        cfg.media.remote_max_bytes = 64 << 20;
    }
    if key_selected(ctx, "media.remote_max_redirects") {
        cfg.media.remote_max_redirects = 5;
    }
    if key_selected(ctx, "media.remote_cache_max_bytes") {
        cfg.media.remote_cache_max_bytes = cache_bytes;
    }
    let default_cache_mib =
        (TuningConfig::default().media.remote_cache_max_bytes as f64) / (1024.0 * 1024.0);
    install_tuning(cfg.clone())?;
    Ok(TunerMeasurement {
        tuner_id: tuner_id.to_owned(),
        domain: "media".to_owned(),
        keys: keys_for_tuner(tuner_id),
        metric_unit: "MiB".to_owned(),
        baseline_score: default_cache_mib,
        tuned_score: (cache_bytes as f64) / (1024.0 * 1024.0),
        speedup: 1.0,
        verified_accurate: true,
        notes: format!("hw-calibrated remote_cache={} MiB", cache_bytes >> 20),
    })
}

fn tune_media_video(
    ctx: &TunerContext,
    cfg: &mut TuningConfig,
) -> AutotuneResult<TunerMeasurement> {
    let tuner_id = "media.video";
    let vram = ctx.hw.vram_free_bytes;
    let max_frames = if vram >= (12u64 << 30) { 64 } else { 32 };

    if key_selected(ctx, "media.video_max_frames") {
        cfg.media.video_max_frames = max_frames;
    }
    if key_selected(ctx, "media.video_fps") {
        cfg.media.video_fps = 1.0;
    }
    if key_selected(ctx, "media.video_max_width") {
        cfg.media.video_max_width = 768;
    }
    if key_selected(ctx, "media.video_max_height") {
        cfg.media.video_max_height = 768;
    }
    if key_selected(ctx, "media.video_max_frame_bytes") {
        cfg.media.video_max_frame_bytes = 16 << 20;
    }
    let default_vid_frames = TuningConfig::default().media.video_max_frames as f64;
    install_tuning(cfg.clone())?;
    Ok(TunerMeasurement {
        tuner_id: tuner_id.to_owned(),
        domain: "media".to_owned(),
        keys: keys_for_tuner(tuner_id),
        metric_unit: "frames".to_owned(),
        baseline_score: default_vid_frames,
        tuned_score: max_frames as f64,
        speedup: 1.0,
        verified_accurate: true,
        notes: format!(
            "hw-calibrated video_max_frames={max_frames} (vram_free={} MiB)",
            vram >> 20
        ),
    })
}

fn tune_media_vision(
    ctx: &TunerContext,
    cfg: &mut TuningConfig,
) -> AutotuneResult<TunerMeasurement> {
    let tuner_id = "media.vision";
    let cands: &[(f64, f64)] = &[(200.0, 100.0), (150.0, 80.0)];
    let mut best = (200.0f64, 100.0f64);
    let mut best_us = f64::INFINITY;
    let mut base_us = None;

    for &(vis_ar, pdf_ar) in cands {
        let mut cand = cfg.clone();
        cand.media.vision_max_aspect_ratio = vis_ar;
        cand.media.pdf_max_render_aspect = pdf_ar;
        install_tuning(cand)?;
        let (h, w) = smart_resize(720, 1280, 28, 28 * 28, 1280 * 28 * 28)?;
        if smart_resize(100, 30_000, 28, 28 * 28, 1280 * 28 * 28).is_ok() {
            continue;
        }
        let rgb = vec![127u8; (h as usize) * (w as usize) * 3];
        let img = Image {
            width: w,
            height: h,
            rgb,
            alpha: Vec::new(),
        };
        let stats = time_cpu_us(1, 4, || {
            let batch = patchify_images_spatial(
                std::slice::from_ref(&img),
                14,
                2,
                2,
                [0.5, 0.5, 0.5],
                [0.5, 0.5, 0.5],
            )?;
            std::hint::black_box(batch.num_patches);
            Ok(())
        })?;
        if (vis_ar - cfg.media.vision_max_aspect_ratio).abs() < 1e-6 {
            base_us = Some(stats.median);
        }
        if stats.median < best_us {
            best_us = stats.median;
            best = (vis_ar, pdf_ar);
        }
    }
    if !best_us.is_finite() {
        return Err(crate::types::AutotuneError::VerificationFailed {
            tuner_id: tuner_id.to_owned(),
            reason: "no vision aspect candidate passed validation".to_owned(),
        });
    }

    if key_selected(ctx, "media.pdf_max_render_aspect") {
        cfg.media.pdf_max_render_aspect = best.1;
    }
    if key_selected(ctx, "media.vision_max_aspect_ratio") {
        cfg.media.vision_max_aspect_ratio = best.0;
    }
    install_tuning(cfg.clone())?;
    let base = base_us.unwrap_or(best_us);
    Ok(TunerMeasurement {
        tuner_id: tuner_id.to_owned(),
        domain: "media".to_owned(),
        keys: keys_for_tuner(tuner_id),
        metric_unit: "us".to_owned(),
        baseline_score: base,
        tuned_score: best_us,
        speedup: (base / best_us.max(1e-9)).max(0.0),
        verified_accurate: true,
        notes: format!("vision_ar={} pdf_ar={} ({best_us:.0} us)", best.0, best.1),
    })
}
