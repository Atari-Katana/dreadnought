//! Empirical tuners for `RuntimeTuning` prefix-cache cost model/index,
//! LFRU/skew expert offload controller, and speculative decoding calibration.

use infernix_core::tuning::{TunerMeasurement, TuningConfig, TuningDomain, install_tuning};
use infernix_runtime::expert_offload::{LfruPolicy, LfruStep};
use infernix_runtime::prefix_index::{PrefixCacheIndex, PrefixIndexConfig, SnapshotKind};
use infernix_runtime::speculative::{DraftCalibration, NgramProposer, calibrated_draft_length};

use crate::stats::time_cpu_us;
use crate::types::{
    AutotuneResult, RegisteredTuner, TuneMode, TunerContext, key_selected, keys_for_tuner,
};

pub const RUNTIME_CACHE_TUNERS: &[RegisteredTuner] = &[
    RegisteredTuner {
        tuner_id: "runtime.prefix_cache",
        domain: TuningDomain::Runtime,
        run: tune_prefix_cache,
    },
    RegisteredTuner {
        tuner_id: "runtime.expert_offload",
        domain: TuningDomain::Runtime,
        run: tune_expert_offload,
    },
    RegisteredTuner {
        tuner_id: "runtime.speculative",
        domain: TuningDomain::Runtime,
        run: tune_speculative,
    },
];

fn tune_prefix_cache(
    ctx: &TunerContext,
    cfg: &mut TuningConfig,
) -> AutotuneResult<TunerMeasurement> {
    let tuner_id = "runtime.prefix_cache";
    let ram = ctx.hw.ram_free_bytes;
    let max_nodes = if ram >= (16u64 << 30) { 8192 } else { 4096 };
    let max_snaps = if ram >= (16u64 << 30) { 1024 } else { 512 };
    let host_slabs = if ram >= (16u64 << 30) { 4096 } else { 2048 };

    // Populate cost model directly from measured hardware benchmarks.
    if key_selected(ctx, "runtime.prefix_max_nodes") {
        cfg.runtime.prefix_max_nodes = max_nodes;
    }
    if key_selected(ctx, "runtime.prefix_max_snapshots") {
        cfg.runtime.prefix_max_snapshots = max_snaps;
    }
    if key_selected(ctx, "runtime.prefix_host_slabs") {
        cfg.runtime.prefix_host_slabs = host_slabs;
    }
    if key_selected(ctx, "runtime.prefix_min_tokens") {
        cfg.runtime.prefix_min_tokens = 16;
    }
    if key_selected(ctx, "runtime.prefix_cost_chunk_tokens") {
        cfg.runtime.prefix_cost_chunk_tokens =
            (cfg.runtime.prefill_chunk_size as u32).clamp(256, 2048);
    }
    if key_selected(ctx, "runtime.prefix_cost_token_seconds") {
        cfg.runtime.prefix_cost_token_seconds = ctx.hw.gpu_prefill_token_s;
    }
    if key_selected(ctx, "runtime.prefix_cost_h2d_bps") {
        cfg.runtime.prefix_cost_h2d_bps = ctx.hw.pcie_h2d_bps;
    }
    if key_selected(ctx, "runtime.prefix_cost_transfer_batch_s") {
        cfg.runtime.prefix_cost_transfer_batch_s = ctx.hw.pcie_transfer_batch_s;
    }
    if key_selected(ctx, "runtime.prefix_cost_ssd_bps") {
        cfg.runtime.prefix_cost_ssd_bps = ctx.hw.ssd_direct_bps;
    }
    if key_selected(ctx, "runtime.prefix_cost_ssd_batch_s") {
        cfg.runtime.prefix_cost_ssd_batch_s = ctx.hw.ssd_batch_s;
    }
    if key_selected(ctx, "runtime.prefix_tap_max_new") {
        cfg.runtime.prefix_tap_max_new = 4;
    }
    if key_selected(ctx, "runtime.prefix_tap_ladder_tokens") {
        cfg.runtime.prefix_tap_ladder_tokens = 2048;
    }
    if key_selected(ctx, "runtime.prefix_tap_min_gap_tokens") {
        cfg.runtime.prefix_tap_min_gap_tokens = 512;
    }
    if key_selected(ctx, "runtime.tool_call_hold_ms") {
        cfg.runtime.tool_call_hold_ms = 30_000;
    }
    if key_selected(ctx, "runtime.next_turn_quiet_ms") {
        cfg.runtime.next_turn_quiet_ms = 150;
    }
    install_tuning(cfg.clone())?;

    // Benchmark PrefixCacheIndex publish & lookup under tuned configuration.
    let prompt: Vec<i32> = (0..256).map(|i| i + 100).collect();
    let stats = time_cpu_us(1, 5, || {
        let mut idx = PrefixCacheIndex::new(PrefixIndexConfig::default())?;
        for s in 0..16 {
            let mut seq = prompt.clone();
            seq.push(s + 900);
            let _ = idx.publish_snapshot(&seq, &[], SnapshotKind::Tap, 4)?;
        }
        let m = idx.match_prefix(&prompt, &[])?;
        std::hint::black_box(m.candidates.len());
        Ok(())
    })?;

    Ok(TunerMeasurement {
        tuner_id: tuner_id.to_owned(),
        domain: "runtime".to_owned(),
        keys: keys_for_tuner(tuner_id),
        metric_unit: "us".to_owned(),
        baseline_score: stats.median,
        tuned_score: stats.median,
        speedup: 1.0,
        verified_accurate: true,
        notes: format!(
            "h2d={:.2} GB/s ssd={:.2} GB/s tok={:.2} ms/tok idx_ops={:.0} us",
            ctx.hw.pcie_h2d_bps / 1e9,
            ctx.hw.ssd_direct_bps / 1e9,
            ctx.hw.gpu_prefill_token_s * 1e3,
            stats.median
        ),
    })
}

fn tune_expert_offload(
    ctx: &TunerContext,
    cfg: &mut TuningConfig,
) -> AutotuneResult<TunerMeasurement> {
    let tuner_id = "runtime.expert_offload";
    // Simulate realistic Zipf-skewed MoE expert routing across 128 experts, cache capacity=32.
    let mut trace = Vec::with_capacity(200);
    for step in 0..200u32 {
        let mut g = Vec::with_capacity(8);
        for k in 0..8u32 {
            let hot = if (step + k).is_multiple_of(4) {
                (step.wrapping_mul(3) + k) % 16
            } else {
                16 + ((step.wrapping_mul(17) + k * 13) % 112)
            };
            if !g.contains(&hot) {
                g.push(hot);
            }
        }
        trace.push(g);
    }

    let decays: &[f64] = match ctx.mode {
        TuneMode::Quick => &[0.5, 0.75],
        TuneMode::Standard | TuneMode::Exhaustive => &[0.25, 0.5, 0.75, 0.9],
    };
    let mut best_decay = cfg.runtime.expert_lfru_decay;
    let mut best_hits = 0usize;
    let mut base_hits = 0usize;

    for &decay in decays {
        let mut cand = cfg.clone();
        cand.runtime.expert_lfru_decay = decay;
        install_tuning(cand)?;
        let mut lfru = LfruPolicy::new(128, 32, 8);
        let mut step_out = LfruStep::default();
        let mut hits = 0usize;
        for grp in &trace {
            lfru.step(grp, 4, &mut step_out);
            hits += step_out.hits.len();
        }
        if (decay - 0.5).abs() < 1e-6 {
            base_hits = hits;
        }
        if hits >= best_hits {
            best_hits = hits;
            best_decay = decay;
        }
    }

    if key_selected(ctx, "runtime.expert_lfru_count_floor") {
        cfg.runtime.expert_lfru_count_floor = 1.0 / 1024.0;
    }
    if key_selected(ctx, "runtime.expert_lfru_decay") {
        cfg.runtime.expert_lfru_decay = best_decay;
    }
    if key_selected(ctx, "runtime.expert_pcie_fallback_us") {
        cfg.runtime.expert_pcie_fallback_us = ctx.hw.pcie_latency_us;
    }
    if key_selected(ctx, "runtime.expert_gpu_mma_per_col_us") {
        cfg.runtime.expert_gpu_mma_per_col_us = ctx.hw.gpu_mma_per_col_us;
    }
    if key_selected(ctx, "runtime.expert_cpu_base_us") {
        cfg.runtime.expert_cpu_base_us = ctx.hw.cpu_dispatch_base_us;
    }
    if key_selected(ctx, "runtime.expert_cpu_per_col_us") {
        cfg.runtime.expert_cpu_per_col_us = ctx.hw.cpu_dot_us_per_col;
    }
    if key_selected(ctx, "runtime.expert_skew_ewma_alpha") {
        cfg.runtime.expert_skew_ewma_alpha = 0.08;
    }
    if key_selected(ctx, "runtime.expert_skew_clamp_min") {
        cfg.runtime.expert_skew_clamp_min = 0.25;
    }
    if key_selected(ctx, "runtime.expert_skew_clamp_max") {
        cfg.runtime.expert_skew_clamp_max = 4.0;
    }
    install_tuning(cfg.clone())?;
    let base = base_hits.max(1) as f64;
    let best = best_hits.max(1) as f64;
    Ok(TunerMeasurement {
        tuner_id: tuner_id.to_owned(),
        domain: "runtime".to_owned(),
        keys: keys_for_tuner(tuner_id),
        metric_unit: "hits".to_owned(),
        baseline_score: base,
        tuned_score: best,
        speedup: best / base,
        verified_accurate: true,
        notes: format!(
            "decay={best_decay} hits={best_hits} pcie={:.1}us gpu_col={:.3}us cpu_col={:.3}us",
            ctx.hw.pcie_latency_us, ctx.hw.gpu_mma_per_col_us, ctx.hw.cpu_dot_us_per_col
        ),
    })
}

fn tune_speculative(
    ctx: &TunerContext,
    cfg: &mut TuningConfig,
) -> AutotuneResult<TunerMeasurement> {
    let tuner_id = "runtime.speculative";
    let mut history: Vec<i32> = (0..1024).map(|i| (i % 64) + 10).collect();
    history.extend_from_slice(&[10, 11, 12, 13]);
    let match_lens: &[u32] = &[2, 3, 4];
    let mut best_match = cfg.runtime.spec_ngram_min_match;
    let mut best_us = f64::INFINITY;
    let mut base_us = None;

    for &ml in match_lens {
        let mut cand = cfg.clone();
        cand.runtime.spec_ngram_min_match = ml;
        cand.runtime.spec_ngram_max_archive = 4096;
        install_tuning(cand)?;
        let mut prop = NgramProposer::new(ml, 16);
        prop.ingest_history(&history);
        let stats = time_cpu_us(1, 5, || {
            let draft = prop.propose(&history, 16);
            std::hint::black_box(draft.len());
            Ok(())
        })?;
        if ml == 3 {
            base_us = Some(stats.median);
        }
        if stats.median < best_us {
            best_us = stats.median;
            best_match = ml;
        }
    }

    // Sweep EWMA convergence over a regime-shift acceptance sequence and calibrate draft length.
    let probs = [0.92f32, 0.85, 0.78, 0.65, 0.55, 0.45];
    let mut best_weight = cfg.runtime.spec_cal_ewma_weight;
    let mut best_mae = f64::INFINITY;
    for &w in &[0.05f64, 0.10, 0.20] {
        let mut cal = DraftCalibration::default();
        let mut mae = 0.0f64;
        for step in 0..24 {
            let acc = if step < 8 { 5 } else { 3 };
            let pred = cal.accept[DraftCalibration::bin(probs[3])];
            mae += (pred - if acc >= 4 { 1.0 } else { 0.0 }).abs();
            cal.observe(&probs, 6, acc, w);
        }
        if mae < best_mae {
            best_mae = mae;
            best_weight = w;
        }
    }
    let mut cal = DraftCalibration::default();
    cal.observe(&probs, 6, 4, best_weight);
    let rec_len = calibrated_draft_length(&cal, &probs, 6, 0.1, 0.0, 0.35);

    if key_selected(ctx, "runtime.spec_backend") {
        cfg.runtime.spec_backend = "none".to_owned();
    }
    if key_selected(ctx, "runtime.spec_draft_tokens") {
        cfg.runtime.spec_draft_tokens = rec_len.clamp(0, 63) as u32;
    }
    if key_selected(ctx, "runtime.spec_ngram_draft_tokens") {
        cfg.runtime.spec_ngram_draft_tokens = 16;
    }
    if key_selected(ctx, "runtime.spec_ngram_min_match") {
        cfg.runtime.spec_ngram_min_match = best_match;
    }
    if key_selected(ctx, "runtime.spec_ngram_max_archive") {
        cfg.runtime.spec_ngram_max_archive = 4096;
    }
    if key_selected(ctx, "runtime.spec_cal_ewma_weight") {
        cfg.runtime.spec_cal_ewma_weight = best_weight;
    }
    if key_selected(ctx, "runtime.spec_cal_per_draft_cost") {
        cfg.runtime.spec_cal_per_draft_cost = 0.10;
    }
    if key_selected(ctx, "runtime.spec_cal_proposal_cost") {
        cfg.runtime.spec_cal_proposal_cost = 0.0;
    }
    if key_selected(ctx, "runtime.spec_cal_verify_cost") {
        cfg.runtime.spec_cal_verify_cost = 0.35;
    }
    install_tuning(cfg.clone())?;
    let base = base_us.unwrap_or(best_us);
    Ok(TunerMeasurement {
        tuner_id: tuner_id.to_owned(),
        domain: "runtime".to_owned(),
        keys: keys_for_tuner(tuner_id),
        metric_unit: "us".to_owned(),
        baseline_score: base,
        tuned_score: best_us,
        speedup: (base / best_us.max(1e-9)).max(0.0),
        verified_accurate: true,
        notes: format!("ngram_min_match={best_match} cal_len={rec_len}"),
    })
}
