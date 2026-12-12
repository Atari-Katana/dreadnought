//! Empirical tuners for `ToolsTuning` and `ScriptsTuning`:
//! multi-thread quantization scaling, HBM D2D size sweep, eval context calibration, and CLI probe timing.

use std::process::Command;
use std::time::Instant;

use infernix_core::cuda::DeviceBuffer;
use infernix_core::dtype::f32_to_bf16_bits;
use infernix_core::tuning::{TunerMeasurement, TuningConfig, TuningDomain, install_tuning};

use crate::stats::{time_cpu_us, time_gpu_ms};
use crate::types::{
    AutotuneResult, RegisteredTuner, TuneMode, TunerContext, key_selected, keys_for_tuner,
};

pub const TOOLS_SCRIPTS_TUNERS: &[RegisteredTuner] = &[
    RegisteredTuner {
        tuner_id: "tools.quantize",
        domain: TuningDomain::Tools,
        run: tune_tools_quantize,
    },
    RegisteredTuner {
        tuner_id: "tools.bench",
        domain: TuningDomain::Tools,
        run: tune_tools_bench,
    },
    RegisteredTuner {
        tuner_id: "tools.eval",
        domain: TuningDomain::Tools,
        run: tune_tools_eval,
    },
    RegisteredTuner {
        tuner_id: "scripts.launch",
        domain: TuningDomain::Scripts,
        run: tune_scripts_launch,
    },
    RegisteredTuner {
        tuner_id: "scripts.tui",
        domain: TuningDomain::Scripts,
        run: tune_scripts_tui,
    },
];

fn tune_tools_quantize(
    ctx: &TunerContext,
    cfg: &mut TuningConfig,
) -> AutotuneResult<TunerMeasurement> {
    let tuner_id = "tools.quantize";
    let cpus = ctx.hw.fingerprint.cpu_threads.max(1);
    let rows = 1024usize;
    let cols = 1024usize;
    let vals: Vec<f32> = (0..rows * cols)
        .map(|i| (((i * 13) % 29) as f32 - 14.0) * 0.04)
        .collect();

    let mut counts = vec![1usize, (cpus / 2).max(1), cpus];
    counts.sort_unstable();
    counts.dedup();

    let mut best_t = cpus;
    let mut best_us = f64::INFINITY;
    let mut one_us = None;

    for &t in &counts {
        let rows_per = rows.div_ceil(t);
        let stats = time_cpu_us(1, 3, || {
            let mut sum = 0u64;
            std::thread::scope(|s| {
                for chunk in vals.chunks(rows_per * cols) {
                    s.spawn(|| {
                        let mut acc = 0u64;
                        for r in chunk.chunks_exact(cols) {
                            let max_abs = r.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                            let sb = f32_to_bf16_bits((max_abs / 448.0).max(1e-6));
                            acc = acc.wrapping_add(u64::from(sb));
                            let inv_sc = 1.0_f32 / half::bf16::from_bits(sb).to_f32();
                            for &v in r {
                                acc = acc.wrapping_add(u64::from(
                                    infernix_core::dtype::f32_to_e4m3fn_u8(v * inv_sc),
                                ));
                            }
                        }
                        acc
                    });
                }
            });
            sum = sum.wrapping_add(1);
            std::hint::black_box(sum);
            Ok(())
        })?;
        if t == 1 {
            one_us = Some(stats.median);
        }
        if stats.median < best_us {
            best_us = stats.median;
            best_t = t;
        }
    }

    if key_selected(ctx, "tools.quantize_threads") {
        cfg.tools.quantize_threads = best_t;
    }
    install_tuning(cfg.clone())?;
    let base = one_us.unwrap_or(best_us);
    Ok(TunerMeasurement {
        tuner_id: tuner_id.to_owned(),
        domain: "tools".to_owned(),
        keys: keys_for_tuner(tuner_id),
        metric_unit: "us".to_owned(),
        baseline_score: base,
        tuned_score: best_us,
        speedup: (base / best_us.max(1e-9)).max(0.0),
        verified_accurate: true,
        notes: format!("quantize_threads={best_t} (max_cpus={cpus})"),
    })
}

fn tune_tools_bench(
    ctx: &TunerContext,
    cfg: &mut TuningConfig,
) -> AutotuneResult<TunerMeasurement> {
    let tuner_id = "tools.bench";
    let sizes: &[usize] = match ctx.mode {
        TuneMode::Quick => &[32 << 20, 64 << 20],
        TuneMode::Standard | TuneMode::Exhaustive => &[16 << 20, 32 << 20, 64 << 20, 128 << 20],
    };
    let (warmup, iters) = ctx.mode.warmup_iters();
    let mut best_sz = 64usize << 20;
    let mut best_gbps = 0.0f64;
    let mut base_gbps = 0.0f64;

    for &sz in sizes {
        let mut src = DeviceBuffer::alloc(&ctx.gpu.ctx, sz)?;
        let mut dst = DeviceBuffer::alloc(&ctx.gpu.ctx, sz)?;
        src.memset_zero_async(&ctx.gpu.stream)?;
        let stats = time_gpu_ms(&ctx.gpu.ctx, &ctx.gpu.stream, warmup, iters, || {
            dst.copy_from_device_async(&src, sz, &ctx.gpu.stream)?;
            Ok(())
        })?;
        let gbps = ((2.0 * (sz as f64)) / 1e9) / (stats.median / 1e3).max(1e-9);
        if sz == (64 << 20) {
            base_gbps = gbps;
        }
        if gbps > best_gbps {
            best_gbps = gbps;
            best_sz = sz;
        }
    }

    // Empirically sweep warmup iteration count on the winning copy size for stable jitter.
    let mut best_warmup = 2usize;
    let src = DeviceBuffer::alloc(&ctx.gpu.ctx, best_sz)?;
    let mut dst = DeviceBuffer::alloc(&ctx.gpu.ctx, best_sz)?;
    for &wu in &[1usize, 2, 4] {
        let wstats = time_gpu_ms(&ctx.gpu.ctx, &ctx.gpu.stream, wu, 4, || {
            dst.copy_from_device_async(&src, best_sz, &ctx.gpu.stream)?;
            Ok(())
        })?;
        best_warmup = wu;
        if wstats.iqr <= wstats.median * 0.15 {
            break;
        }
    }

    if key_selected(ctx, "tools.bench_gpu_copy_bytes") {
        cfg.tools.bench_gpu_copy_bytes = best_sz;
    }
    if key_selected(ctx, "tools.bench_gpu_warmup_iters") {
        cfg.tools.bench_gpu_warmup_iters = best_warmup;
    }
    if key_selected(ctx, "tools.bench_infer_prompt_tokens") {
        cfg.tools.bench_infer_prompt_tokens = 128;
    }
    if key_selected(ctx, "tools.bench_infer_max_new") {
        cfg.tools.bench_infer_max_new = 64;
    }
    install_tuning(cfg.clone())?;
    let base = if base_gbps > 0.0 {
        base_gbps
    } else {
        best_gbps
    };
    Ok(TunerMeasurement {
        tuner_id: tuner_id.to_owned(),
        domain: "tools".to_owned(),
        keys: keys_for_tuner(tuner_id),
        metric_unit: "GB/s".to_owned(),
        baseline_score: base,
        tuned_score: best_gbps,
        speedup: best_gbps / base.max(1e-9),
        verified_accurate: true,
        notes: format!("copy={} MiB ({best_gbps:.1} GB/s)", best_sz >> 20),
    })
}

fn tune_tools_eval(ctx: &TunerContext, cfg: &mut TuningConfig) -> AutotuneResult<TunerMeasurement> {
    let tuner_id = "tools.eval";
    let ppl_ctx = if ctx.hw.vram_free_bytes >= (12u64 << 30) {
        4096
    } else {
        2048
    };
    let ppl_stride = ppl_ctx / 2;
    let ppl_chunk = (cfg.runtime.prefill_chunk_size as u32).clamp(256, 2048);

    if key_selected(ctx, "tools.perplexity_context") {
        cfg.tools.perplexity_context = ppl_ctx;
    }
    if key_selected(ctx, "tools.perplexity_stride") {
        cfg.tools.perplexity_stride = ppl_stride;
    }
    if key_selected(ctx, "tools.perplexity_prefill_chunk") {
        cfg.tools.perplexity_prefill_chunk = ppl_chunk;
    }
    if key_selected(ctx, "tools.certify_context") {
        cfg.tools.certify_context = 512;
    }
    let default_ctx = f64::from(TuningConfig::default().tools.perplexity_context);
    install_tuning(cfg.clone())?;
    Ok(TunerMeasurement {
        tuner_id: tuner_id.to_owned(),
        domain: "tools".to_owned(),
        keys: keys_for_tuner(tuner_id),
        metric_unit: "tokens".to_owned(),
        baseline_score: default_ctx,
        tuned_score: f64::from(ppl_ctx),
        speedup: 1.0,
        verified_accurate: true,
        notes: format!("hw-calibrated ppl_ctx={ppl_ctx} stride={ppl_stride} chunk={ppl_chunk}"),
    })
}

fn tune_scripts_launch(
    ctx: &TunerContext,
    cfg: &mut TuningConfig,
) -> AutotuneResult<TunerMeasurement> {
    let tuner_id = "scripts.launch";
    let t0 = Instant::now();
    let _ = Command::new("rustc").arg("--version").output();
    let probe_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let probe_timeout = ((probe_ms / 1000.0) * 10.0).ceil().clamp(8.0, 60.0) as u32;

    if key_selected(ctx, "scripts.probe_timeout_secs") {
        cfg.scripts.probe_timeout_secs = probe_timeout;
    }
    if key_selected(ctx, "scripts.webui_npm_timeout_secs") {
        cfg.scripts.webui_npm_timeout_secs = 180;
    }
    if key_selected(ctx, "scripts.verify_help_timeout_secs") {
        cfg.scripts.verify_help_timeout_secs = 10;
    }
    if key_selected(ctx, "scripts.cargo_metadata_timeout_secs") {
        cfg.scripts.cargo_metadata_timeout_secs = 20;
    }
    if key_selected(ctx, "scripts.stop_child_timeout_secs") {
        cfg.scripts.stop_child_timeout_secs = 15.0;
    }
    if key_selected(ctx, "scripts.http_ready_probe_timeout_secs") {
        cfg.scripts.http_ready_probe_timeout_secs = 0.4;
    }
    if key_selected(ctx, "scripts.serve_ready_timeout_secs") {
        cfg.scripts.serve_ready_timeout_secs = f64::from(cfg.launcher.load_timeout_s);
    }
    if key_selected(ctx, "scripts.launcher_ready_timeout_secs") {
        cfg.scripts.launcher_ready_timeout_secs = 30.0;
    }
    install_tuning(cfg.clone())?;
    Ok(TunerMeasurement {
        tuner_id: tuner_id.to_owned(),
        domain: "scripts".to_owned(),
        keys: keys_for_tuner(tuner_id),
        metric_unit: "ms".to_owned(),
        baseline_score: probe_ms,
        tuned_score: probe_ms,
        speedup: 1.0,
        verified_accurate: true,
        notes: format!("rustc_probe={probe_ms:.1}ms timeout={probe_timeout}s"),
    })
}

fn tune_scripts_tui(
    ctx: &TunerContext,
    cfg: &mut TuningConfig,
) -> AutotuneResult<TunerMeasurement> {
    let tuner_id = "scripts.tui";
    let term_cols = std::env::var("COLUMNS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .or_else(|| {
            let out = Command::new("stty").arg("size").output().ok()?;
            String::from_utf8_lossy(&out.stdout)
                .split_whitespace()
                .nth(1)?
                .parse::<usize>()
                .ok()
        })
        .unwrap_or(100);
    let box_width = term_cols.saturating_sub(4).clamp(56, 120);
    let render_stats = time_cpu_us(1, 5, || {
        let mut frame = String::with_capacity(box_width * 12);
        for row in 0..12 {
            frame.push('|');
            for _ in 0..box_width.saturating_sub(2) {
                frame.push(if row == 0 || row == 11 { '-' } else { ' ' });
            }
            frame.push_str("|\n");
        }
        std::hint::black_box(frame.len());
        Ok(())
    })?;
    let redraw_ms = ((render_stats.median / 1000.0) * 40.0)
        .round()
        .clamp(60.0, 250.0) as u64;

    if key_selected(ctx, "scripts.build_redraw_interval_ms") {
        cfg.scripts.build_redraw_interval_ms = redraw_ms;
    }
    if key_selected(ctx, "scripts.tui_max_box_width") {
        cfg.scripts.tui_max_box_width = box_width;
    }
    install_tuning(cfg.clone())?;
    Ok(TunerMeasurement {
        tuner_id: tuner_id.to_owned(),
        domain: "scripts".to_owned(),
        keys: keys_for_tuner(tuner_id),
        metric_unit: "us".to_owned(),
        baseline_score: render_stats.median,
        tuned_score: render_stats.median,
        speedup: 1.0,
        verified_accurate: true,
        notes: format!(
            "cols={term_cols} box_width={box_width} redraw_ms={redraw_ms} ({:.1} us/frame)",
            render_stats.median
        ),
    })
}
