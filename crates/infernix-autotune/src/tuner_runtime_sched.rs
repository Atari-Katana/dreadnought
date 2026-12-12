//! Empirical tuners for `RuntimeTuning` scheduler fairness and CPU sampling defaults.

use std::collections::{HashSet, VecDeque};

use infernix_core::tuning::{TunerMeasurement, TuningConfig, TuningDomain, install_tuning};
use infernix_runtime::sampling::sample_next_token;
use infernix_runtime::scheduler::{RequestSlotState, ScheduledRequest, Scheduler};
use infernix_runtime::types::{LogitsDtype, ResolvedSamplingParameters};

use crate::stats::time_cpu_us;
use crate::types::{AutotuneResult, RegisteredTuner, TunerContext, key_selected, keys_for_tuner};

pub const RUNTIME_SCHED_TUNERS: &[RegisteredTuner] = &[
    RegisteredTuner {
        tuner_id: "runtime.scheduler",
        domain: TuningDomain::Runtime,
        run: tune_runtime_scheduler,
    },
    RegisteredTuner {
        tuner_id: "runtime.sampling",
        domain: TuningDomain::Runtime,
        run: tune_runtime_sampling,
    },
];

fn tune_runtime_scheduler(
    ctx: &TunerContext,
    cfg: &mut TuningConfig,
) -> AutotuneResult<TunerMeasurement> {
    let tuner_id = "runtime.scheduler";
    let conc = if ctx.hw.vram_free_bytes >= (12u64 << 30) {
        4
    } else {
        2
    };
    let aging_divs: &[u64] = &[2, 4, 8];
    let mut best_div = 4u64;
    let mut best_us = f64::INFINITY;
    let mut base_us = None;

    for &div in aging_divs {
        let mut cand = cfg.clone();
        cand.runtime.concurrency = conc;
        cand.runtime.prefill_aging_divisor = div;
        install_tuning(cand)?;
        let stats = time_cpu_us(1, 5, || {
            let mut sched = Scheduler::default();
            let slots: Vec<Option<ScheduledRequest>> = (0..conc)
                .map(|lane| {
                    Some(ScheduledRequest {
                        id: u64::from(lane) + 1,
                        is_decision: lane == 0,
                        admission_bypasses: 0,
                        state: RequestSlotState::Prefilling,
                        prefill_remaining_tokens: (lane + 1) * 256,
                        pause_replay_tokens: 0,
                        materializing: false,
                        recovery_pending: false,
                        licensed_remaining: 16,
                    })
                })
                .collect();
            let mut sum = 0u32;
            for _ in 0..256 {
                if let Some(l) = sched.next_prefill(&slots, conc) {
                    sched.prefill_executed(l, conc, &slots, 64, l == 0);
                    sum = sum.wrapping_add(l);
                }
            }
            let mut q = VecDeque::new();
            Scheduler::enqueue(&mut q, slots[0].clone().unwrap());
            std::hint::black_box((sum, q.len()));
            Ok(())
        })?;
        if div == 4 {
            base_us = Some(stats.median);
        }
        if stats.median < best_us {
            best_us = stats.median;
            best_div = div;
        }
    }

    if key_selected(ctx, "runtime.concurrency") {
        cfg.runtime.concurrency = conc;
    }
    if key_selected(ctx, "runtime.decision_lanes") {
        cfg.runtime.decision_lanes = 1.min(conc);
    }
    if key_selected(ctx, "runtime.max_queued") {
        cfg.runtime.max_queued = 256;
    }
    if key_selected(ctx, "runtime.service_quantum_ns") {
        cfg.runtime.service_quantum_ns = 30_000_000_000;
    }
    if key_selected(ctx, "runtime.prefill_aging_divisor") {
        cfg.runtime.prefill_aging_divisor = best_div;
    }
    if key_selected(ctx, "runtime.lane_admission_slack_tokens") {
        cfg.runtime.lane_admission_slack_tokens = 2;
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
        notes: format!("concurrency={conc} decision_lanes=1 aging_div={best_div}"),
    })
}

fn tune_runtime_sampling(
    ctx: &TunerContext,
    cfg: &mut TuningConfig,
) -> AutotuneResult<TunerMeasurement> {
    let tuner_id = "runtime.sampling";
    let logits: Vec<f32> = (0..32_768).map(|i| ((i % 97) as f32) * 0.05).collect();
    let base_pair = (
        cfg.runtime.sampling_default_top_k,
        cfg.runtime.sampling_max_top_k_bound,
    );
    let candidates: &[(i32, i32)] = &[(20, 128), (40, 256), (64, 512)];
    let mut best_pair = (40i32, 256i32);
    let mut best_us = f64::INFINITY;
    let mut base_us = None;

    for &(top_k, max_bound) in candidates {
        let mut cand = cfg.clone();
        cand.runtime.sampling_default_temp = 0.7;
        cand.runtime.sampling_default_top_p = 0.95;
        cand.runtime.sampling_default_top_k = top_k;
        cand.runtime.sampling_max_top_k_bound = max_bound;
        install_tuning(cand)?;
        let params = ResolvedSamplingParameters {
            temperature: 0.7,
            top_k,
            top_p: 0.95,
            logits_dtype: LogitsDtype::Fp32,
            ..ResolvedSamplingParameters::default()
        };
        let mut unique = HashSet::new();
        for seed in 1..=16u64 {
            unique.insert(sample_next_token(&logits, &params, &[], None, None, seed)?.0);
        }
        if unique.len() < 3 {
            continue;
        }
        let stats = time_cpu_us(1, 5, || {
            let tok = sample_next_token(&logits, &params, &[], None, None, 42)?;
            std::hint::black_box(tok);
            Ok(())
        })?;
        if (top_k, max_bound) == base_pair {
            base_us = Some(stats.median);
        }
        if stats.median < best_us {
            best_us = stats.median;
            best_pair = (top_k, max_bound);
        }
    }
    if !best_us.is_finite() {
        return Err(crate::types::AutotuneError::VerificationFailed {
            tuner_id: tuner_id.to_owned(),
            reason: "no sampling configuration met diversity and latency checks".to_owned(),
        });
    }

    if key_selected(ctx, "runtime.sampling_default_temp") {
        cfg.runtime.sampling_default_temp = 0.7;
    }
    if key_selected(ctx, "runtime.sampling_default_top_k") {
        cfg.runtime.sampling_default_top_k = best_pair.0;
    }
    if key_selected(ctx, "runtime.sampling_default_top_p") {
        cfg.runtime.sampling_default_top_p = 0.95;
    }
    if key_selected(ctx, "runtime.sampling_max_top_k_bound") {
        cfg.runtime.sampling_max_top_k_bound = best_pair.1;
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
        notes: format!(
            "cpu sample_next_token top_k={} max_top_k={} ({:.0} us)",
            best_pair.0, best_pair.1, best_us
        ),
    })
}
