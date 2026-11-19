use crate::mutator::NelderMeadMutator;
use crate::store::LineageStore;
use crate::trace::{TraceRingBuffer, WorkloadTrace};
use dreadnought_core::{EnginePolicy, EngineState};
use smallvec::SmallVec;
use std::sync::Arc;
use tokio_util::sync::CancellationToken;

/// Maximum permissible absolute floating-point logit drift between baseline and candidate kernels/policies.
pub const MAX_LOGIT_PARITY_EPSILON: f32 = 1e-3;

/// Minimum required median tok/s gain (+1.5%) to promote a new generation.
pub const MIN_THROUGHPUT_GAIN_RATIO: f64 = 1.015;

#[derive(Clone, Debug)]
pub struct TraceReplaySample {
    /// Measured tokens per second for this single trace replay.
    pub measured_tps: f64,
    /// Candidate logits sampled at the exact `(token_idx, logit_val)` positions of `trace.golden_logit_anchors`.
    pub candidate_logit_anchors: SmallVec<[(u32, f32); 16]>,
}

/// Implemented by the GPU execution harness to replay a captured trace inside an isolated scratch context.
pub trait SandboxReplayRunner: Send + Sync {
    fn replay_trace(
        &self,
        policy: &EnginePolicy,
        trace: &WorkloadTrace,
        cancel: &CancellationToken,
    ) -> Result<TraceReplaySample, &'static str>;
}

#[derive(Clone, Debug, PartialEq)]
pub enum EvolutionOutcome {
    Promoted {
        new_generation: u64,
        old_tps: f64,
        new_tps: f64,
    },
    RejectedParity {
        max_abs_drift: f32,
    },
    RejectedInsufficientGain {
        baseline_tps: f64,
        candidate_tps: f64,
    },
    PreemptedOrEmpty,
}

/// Complete Recursive Self-Improvement pipeline (`Observer` + `Mutator` + `Verifier` + `LineageStore`).
pub struct RsiPipeline<R: SandboxReplayRunner> {
    traces: Arc<TraceRingBuffer>,
    mutator: NelderMeadMutator,
    runner: Arc<R>,
    store: Option<Arc<LineageStore>>,
    replay_traces_per_eval: usize,
}

impl<R: SandboxReplayRunner> RsiPipeline<R> {
    pub fn new(
        seed_policy: &EnginePolicy,
        traces: Arc<TraceRingBuffer>,
        runner: Arc<R>,
        store: Option<Arc<LineageStore>>,
        replay_traces_per_eval: usize,
    ) -> Self {
        Self {
            traces,
            mutator: NelderMeadMutator::new(seed_policy),
            runner,
            store,
            replay_traces_per_eval: replay_traces_per_eval.max(1),
        }
    }

    pub fn quarantined_count(&self) -> usize {
        self.mutator.quarantined_count()
    }

    /// Executes a single preemptible RSI evolution step.
    pub fn step_evolution(
        &self,
        engine_state: &EngineState,
        cancel: &CancellationToken,
    ) -> EvolutionOutcome {
        if cancel.is_cancelled() {
            return EvolutionOutcome::PreemptedOrEmpty;
        }
        let workload = self.traces.snapshot(self.replay_traces_per_eval);
        if workload.is_empty() {
            return EvolutionOutcome::PreemptedOrEmpty;
        }

        let mut baseline = (*engine_state.active_policy.load_full()).clone();
        // Calibrate generation-0 baseline throughput on first idle pass if unmeasured
        if baseline.measured_tps <= 0.0 {
            match self.evaluate_policy(&baseline, &workload, cancel) {
                Ok((_, None, median_tps)) => {
                    baseline.measured_tps = median_tps;
                    engine_state
                        .active_policy
                        .store(Arc::new(baseline.clone()));
                }
                _ => return EvolutionOutcome::PreemptedOrEmpty,
            }
        }
        if cancel.is_cancelled() {
            return EvolutionOutcome::PreemptedOrEmpty;
        }

        let mut candidate = self.mutator.propose_next(&baseline);
        match self.evaluate_policy(&candidate, &workload, cancel) {
            Err(_) => EvolutionOutcome::PreemptedOrEmpty,
            Ok((false, Some(drift), _)) => {
                self.mutator.record_observation(&candidate, false, 0.0);
                EvolutionOutcome::RejectedParity {
                    max_abs_drift: drift,
                }
            }
            Ok((true, _, candidate_tps)) => {
                self.mutator
                    .record_observation(&candidate, true, candidate_tps);
                if candidate_tps > baseline.measured_tps * MIN_THROUGHPUT_GAIN_RATIO {
                    let old_tps = baseline.measured_tps;
                    candidate.generation = baseline.generation + 1;
                    candidate.measured_tps = candidate_tps;
                    if let Some(ref db) = self.store {
                        let _ = db.commit_generation(&candidate);
                    }
                    let new_gen = candidate.generation;
                    engine_state.active_policy.store(Arc::new(candidate));
                    EvolutionOutcome::Promoted {
                        new_generation: new_gen,
                        old_tps,
                        new_tps: candidate_tps,
                    }
                } else {
                    EvolutionOutcome::RejectedInsufficientGain {
                        baseline_tps: baseline.measured_tps,
                        candidate_tps,
                    }
                }
            }
            Ok((false, None, _)) => EvolutionOutcome::PreemptedOrEmpty,
        }
    }

    fn evaluate_policy(
        &self,
        policy: &EnginePolicy,
        workload: &[WorkloadTrace],
        cancel: &CancellationToken,
    ) -> Result<(bool, Option<f32>, f64), &'static str> {
        let mut tps_samples = Vec::with_capacity(workload.len());
        for trace in workload {
            if cancel.is_cancelled() {
                return Err("preempted");
            }
            let sample = self.runner.replay_trace(policy, trace, cancel)?;
            if sample.candidate_logit_anchors.len() != trace.golden_logit_anchors.len() {
                return Ok((false, Some(f32::INFINITY), 0.0));
            }
            for (&(gold_tok, gold_val), &(cand_tok, cand_val)) in trace
                .golden_logit_anchors
                .iter()
                .zip(sample.candidate_logit_anchors.iter())
            {
                if gold_tok != cand_tok {
                    return Ok((false, Some(f32::INFINITY), 0.0));
                }
                let drift = (cand_val - gold_val).abs();
                if drift > MAX_LOGIT_PARITY_EPSILON {
                    return Ok((false, Some(drift), 0.0));
                }
            }
            tps_samples.push(sample.measured_tps);
        }
        tps_samples.sort_by(|a, b| a.total_cmp(b));
        let mid = tps_samples.len() / 2;
        let median_tps = if tps_samples.len() % 2 == 1 {
            tps_samples[mid]
        } else {
            0.5 * (tps_samples[mid - 1] + tps_samples[mid])
        };
        Ok((true, None, median_tps))
    }
}
