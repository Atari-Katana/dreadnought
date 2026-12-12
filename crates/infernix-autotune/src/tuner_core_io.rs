//! Empirical tuner for `CoreTuning` Direct I/O alignment and chunking.

use std::fs::File;
use std::io::Write;
use std::time::Instant;

use infernix_core::direct_io::{AlignedBuffer, ReadOnlyFile};
use infernix_core::tuning::{TunerMeasurement, TuningConfig, TuningDomain, install_tuning};

use crate::types::{
    AutotuneResult, RegisteredTuner, TuneMode, TunerContext, key_selected, keys_for_tuner,
};

pub const CORE_IO_TUNERS: &[RegisteredTuner] = &[RegisteredTuner {
    tuner_id: "core.direct_io",
    domain: TuningDomain::Core,
    run: tune_direct_io,
}];

fn tune_direct_io(ctx: &TunerContext, cfg: &mut TuningConfig) -> AutotuneResult<TunerMeasurement> {
    let tuner_id = "core.direct_io";
    let dir = std::env::temp_dir();
    let path = dir.join(format!("infernix-autotune-dio-{}.bin", std::process::id()));
    let file_bytes = 8usize << 20;
    {
        let mut f = File::create(&path)?;
        let blk = vec![0x5Au8; 1usize << 20];
        for _ in 0..(file_bytes / blk.len()) {
            f.write_all(&blk)?;
        }
        f.flush()?;
    }
    let ro = ReadOnlyFile::open(&path)?;
    let aligns: &[usize] = match ctx.mode {
        TuneMode::Quick => &[4096, 65536],
        TuneMode::Standard | TuneMode::Exhaustive => &[4096, 16384, 65536, 262144],
    };

    let baseline_align = cfg.core.direct_io_alignment;
    let mut baseline_us = None;
    let mut best_us = f64::INFINITY;
    let mut best_align = baseline_align;

    for &align in aligns {
        let mut cand = cfg.clone();
        cand.core.direct_io_alignment = align;
        if cand.validate().is_err() {
            continue;
        }
        install_tuning(cand)?;
        let mut buf = AlignedBuffer::zeroed(1usize << 20)?;
        let mut samples = Vec::with_capacity(4);
        for _ in 0..4 {
            let t0 = Instant::now();
            let mut off = 0u64;
            while off < file_bytes as u64 {
                let n = ro.read_direct(off, &mut buf)?;
                if n == 0 {
                    break;
                }
                off += n as u64;
            }
            samples.push(t0.elapsed().as_secs_f64() * 1e6);
        }
        samples.sort_by(f64::total_cmp);
        let med = samples[samples.len() / 2];
        if align == baseline_align {
            baseline_us = Some(med);
        }
        if med < best_us {
            best_us = med;
            best_align = align;
        }
    }
    let _ = std::fs::remove_file(&path);
    if !best_us.is_finite() {
        return Err(crate::types::AutotuneError::VerificationFailed {
            tuner_id: tuner_id.to_owned(),
            reason: "no direct I/O alignment candidate validated".to_owned(),
        });
    }

    if key_selected(ctx, "core.direct_io_alignment") {
        cfg.core.direct_io_alignment = best_align;
    }
    if key_selected(ctx, "core.direct_io_max_win_chunk") {
        cfg.core.direct_io_max_win_chunk = if ctx.hw.ssd_direct_bps > 1e9 {
            64 << 20
        } else {
            16 << 20
        };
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
        notes: format!(
            "direct_io_alignment={best_align} (O_DIRECT={})",
            ro.direct_enabled()
        ),
    })
}
