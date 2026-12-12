//! Empirical tuners for `LauncherTuning`: HTTP limits, supervisor timeouts,
//! SHA-256 streaming download chunk sizing, and telemetry ring buffer capacities.

use infernix_core::tuning::{TunerMeasurement, TuningConfig, TuningDomain, install_tuning};
use sha2::{Digest, Sha256};

use crate::stats::time_cpu_us;
use crate::types::{
    AutotuneResult, RegisteredTuner, TuneMode, TunerContext, key_selected, keys_for_tuner,
};

pub const LAUNCHER_TUNERS: &[RegisteredTuner] = &[
    RegisteredTuner {
        tuner_id: "launcher.http",
        domain: TuningDomain::Launcher,
        run: tune_launcher_http,
    },
    RegisteredTuner {
        tuner_id: "launcher.supervisor",
        domain: TuningDomain::Launcher,
        run: tune_launcher_supervisor,
    },
    RegisteredTuner {
        tuner_id: "launcher.download",
        domain: TuningDomain::Launcher,
        run: tune_launcher_download,
    },
    RegisteredTuner {
        tuner_id: "launcher.buffers",
        domain: TuningDomain::Launcher,
        run: tune_launcher_buffers,
    },
];

fn tune_launcher_http(
    ctx: &TunerContext,
    cfg: &mut TuningConfig,
) -> AutotuneResult<TunerMeasurement> {
    let tuner_id = "launcher.http";
    let proxy_max = (ctx.hw.ram_free_bytes / 256).clamp(32 << 20, 128 << 20) as usize;
    if key_selected(ctx, "launcher.default_host") && cfg.launcher.default_host.is_empty() {
        cfg.launcher.default_host = "127.0.0.1".to_owned();
    }
    if key_selected(ctx, "launcher.default_port") && cfg.launcher.default_port == 0 {
        cfg.launcher.default_port = 1234;
    }
    if key_selected(ctx, "launcher.proxy_max_request_bytes") {
        cfg.launcher.proxy_max_request_bytes = proxy_max;
    }
    if key_selected(ctx, "launcher.http_connect_timeout_secs") {
        cfg.launcher.http_connect_timeout_secs = 15;
    }
    install_tuning(cfg.clone())?;
    Ok(TunerMeasurement {
        tuner_id: tuner_id.to_owned(),
        domain: "launcher".to_owned(),
        keys: keys_for_tuner(tuner_id),
        metric_unit: "MiB".to_owned(),
        baseline_score: 64.0,
        tuned_score: (proxy_max as f64) / (1024.0 * 1024.0),
        speedup: 1.0,
        verified_accurate: true,
        notes: format!("proxy_max={} MiB", proxy_max >> 20),
    })
}

fn tune_launcher_supervisor(
    ctx: &TunerContext,
    cfg: &mut TuningConfig,
) -> AutotuneResult<TunerMeasurement> {
    let tuner_id = "launcher.supervisor";
    let ssd_gbps = (ctx.hw.ssd_seq_bps / 1e9).max(0.2);
    let load_timeout = ((32.0 / ssd_gbps) * 4.0 + 180.0).clamp(180.0, 1800.0) as u32;
    let ram_floor = if ctx.hw.fingerprint.ram_total_bytes >= (32u64 << 30) {
        1024u32
    } else {
        512u32
    };

    if key_selected(ctx, "launcher.scan_depth") {
        cfg.launcher.scan_depth = 3;
    }
    if key_selected(ctx, "launcher.drain_timeout_s") {
        cfg.launcher.drain_timeout_s = 30;
    }
    if key_selected(ctx, "launcher.load_timeout_s") {
        cfg.launcher.load_timeout_s = load_timeout;
    }
    if key_selected(ctx, "launcher.stop_timeout_s") {
        cfg.launcher.stop_timeout_s = 10;
    }
    if key_selected(ctx, "launcher.hang_timeout_s") {
        cfg.launcher.hang_timeout_s = 900;
    }
    if key_selected(ctx, "launcher.stall_timeout_s") {
        cfg.launcher.stall_timeout_s = 120;
    }
    if key_selected(ctx, "launcher.load_ram_floor_mib") {
        cfg.launcher.load_ram_floor_mib = ram_floor;
    }
    if key_selected(ctx, "launcher.watchdog_tick_ms") {
        cfg.launcher.watchdog_tick_ms = 2000;
    }
    if key_selected(ctx, "launcher.crash_loop_window_secs") {
        cfg.launcher.crash_loop_window_secs = 120;
    }
    if key_selected(ctx, "launcher.crash_loop_max_restarts") {
        cfg.launcher.crash_loop_max_restarts = 3;
    }
    install_tuning(cfg.clone())?;
    Ok(TunerMeasurement {
        tuner_id: tuner_id.to_owned(),
        domain: "launcher".to_owned(),
        keys: keys_for_tuner(tuner_id),
        metric_unit: "s".to_owned(),
        baseline_score: 600.0,
        tuned_score: f64::from(load_timeout),
        speedup: 1.0,
        verified_accurate: true,
        notes: format!("load_timeout={load_timeout}s ram_floor={ram_floor} MiB"),
    })
}

fn tune_launcher_download(
    ctx: &TunerContext,
    cfg: &mut TuningConfig,
) -> AutotuneResult<TunerMeasurement> {
    let tuner_id = "launcher.download";
    let payload = vec![0x5Eu8; 16usize << 20];
    let chunk_sizes: &[usize] = match ctx.mode {
        TuneMode::Quick => &[64 << 10, 256 << 10, 1 << 20],
        TuneMode::Standard | TuneMode::Exhaustive => {
            &[16 << 10, 64 << 10, 256 << 10, 1 << 20, 4 << 20]
        }
    };
    let mut best_chunk = cfg.launcher.download_sha256_chunk_bytes;
    let mut best_us = f64::INFINITY;
    let mut base_us = None;

    for &cs in chunk_sizes {
        let stats = time_cpu_us(1, 3, || {
            let mut hasher = Sha256::new();
            for blk in payload.chunks(cs) {
                hasher.update(blk);
            }
            let digest = hasher.finalize();
            std::hint::black_box(digest);
            Ok(())
        })?;
        if cs == (256 << 10) {
            base_us = Some(stats.median);
        }
        if stats.median < best_us {
            best_us = stats.median;
            best_chunk = cs;
        }
    }

    let conns = (ctx.hw.fingerprint.cpu_threads / 2).clamp(2, 8) as u32;
    if key_selected(ctx, "launcher.download_connections") {
        cfg.launcher.download_connections = conns;
    }
    if key_selected(ctx, "launcher.download_max_retries") {
        cfg.launcher.download_max_retries = 3;
    }
    if key_selected(ctx, "launcher.download_retry_backoff_ms") {
        cfg.launcher.download_retry_backoff_ms = 500;
    }
    if key_selected(ctx, "launcher.download_sha256_chunk_bytes") {
        cfg.launcher.download_sha256_chunk_bytes = best_chunk;
    }
    install_tuning(cfg.clone())?;
    let base = base_us.unwrap_or(best_us);
    Ok(TunerMeasurement {
        tuner_id: tuner_id.to_owned(),
        domain: "launcher".to_owned(),
        keys: keys_for_tuner(tuner_id),
        metric_unit: "us".to_owned(),
        baseline_score: base,
        tuned_score: best_us,
        speedup: (base / best_us.max(1e-9)).max(0.0),
        verified_accurate: true,
        notes: format!("sha256_chunk={} KiB conns={conns}", best_chunk >> 10),
    })
}

fn tune_launcher_buffers(
    ctx: &TunerContext,
    cfg: &mut TuningConfig,
) -> AutotuneResult<TunerMeasurement> {
    let tuner_id = "launcher.buffers";
    let scale = if ctx.hw.ram_free_bytes >= (16u64 << 30) {
        2
    } else {
        1
    };
    if key_selected(ctx, "launcher.child_logs_cap") {
        cfg.launcher.child_logs_cap = 2000 * scale;
    }
    if key_selected(ctx, "launcher.telemetry_history_cap") {
        cfg.launcher.telemetry_history_cap = 300 * scale;
    }
    if key_selected(ctx, "launcher.event_store_cap") {
        cfg.launcher.event_store_cap = 1000 * scale;
    }
    if key_selected(ctx, "launcher.activity_cap") {
        cfg.launcher.activity_cap = 500 * scale;
    }
    if key_selected(ctx, "launcher.sse_usage_tail_cap") {
        cfg.launcher.sse_usage_tail_cap = 16 * 1024;
    }
    install_tuning(cfg.clone())?;
    Ok(TunerMeasurement {
        tuner_id: tuner_id.to_owned(),
        domain: "launcher".to_owned(),
        keys: keys_for_tuner(tuner_id),
        metric_unit: "entries".to_owned(),
        baseline_score: 2000.0,
        tuned_score: cfg.launcher.child_logs_cap as f64,
        speedup: 1.0,
        verified_accurate: true,
        notes: format!("child_logs_cap={}", cfg.launcher.child_logs_cap),
    })
}
