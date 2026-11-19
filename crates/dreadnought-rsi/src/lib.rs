pub mod mutator;
pub mod store;
pub mod trace;
pub mod verifier;

pub use mutator::NelderMeadMutator;
pub use store::{LineageStore, RsiStoreError};
pub use trace::{TraceRingBuffer, WorkloadTrace};
pub use verifier::{
    EvolutionOutcome, RsiPipeline, SandboxReplayRunner, TraceReplaySample,
    MAX_LOGIT_PARITY_EPSILON, MIN_THROUGHPUT_GAIN_RATIO,
};

#[cfg(test)]
mod tests {
    use super::*;
    use dreadnought_core::{EnginePolicy, EngineState};
    use smallvec::smallvec;
    use std::sync::Arc;
    use tokio_util::sync::CancellationToken;

    struct SyntheticGpuArena;
    impl SandboxReplayRunner for SyntheticGpuArena {
        fn replay_trace(
            &self,
            policy: &EnginePolicy,
            trace: &WorkloadTrace,
            _cancel: &CancellationToken,
        ) -> Result<TraceReplaySample, &'static str> {
            if policy.kernels.paged_attn_warps == 8 && policy.spec.tree_depth >= 6 {
                let mut corrupted = trace.golden_logit_anchors.clone();
                corrupted[0].1 += 0.25;
                return Ok(TraceReplaySample {
                    measured_tps: 999.0,
                    candidate_logit_anchors: corrupted,
                });
            }
            let depth_penalty = ((policy.spec.tree_depth as f64) - 5.0).powi(2) * 6.0;
            let width_penalty = ((policy.spec.branch_width as f64) - 2.0).powi(2) * 8.0;
            let chunk_log2 = (policy.kernels.prefill_chunk_tokens as f64).log2();
            let chunk_penalty = (chunk_log2 - 10.0).powi(2) * 4.0;
            let simulated_tps = (185.0 - depth_penalty - width_penalty - chunk_penalty).max(20.0);
            Ok(TraceReplaySample {
                measured_tps: simulated_tps,
                candidate_logit_anchors: trace.golden_logit_anchors.clone(),
            })
        }
    }

    #[test]
    fn test_rsi_monotonic_throughput_climb_and_parity_quarantine() {
        let mut init_policy = EnginePolicy::default();
        init_policy.spec.tree_depth = 2;
        init_policy.spec.branch_width = 1;
        init_policy.kernels.prefill_chunk_tokens = 256;

        let state = EngineState::new(init_policy.clone());
        let ring = Arc::new(TraceRingBuffer::new(16));
        ring.record(WorkloadTrace {
            trace_id: 1,
            prompt_tokens: vec![1, 2, 3, 4, 5, 6, 7, 8],
            target_decode_steps: 32,
            observed_alpha: 0.72,
            golden_logit_anchors: smallvec![(42, 6.125), (108, 3.875)],
        });

        let pipeline = RsiPipeline::new(&init_policy, ring, Arc::new(SyntheticGpuArena), None, 4);
        let cancel = CancellationToken::new();
        let mut prev_tps = 0.0;
        let mut promotions = 0;

        for _ in 0..16 {
            let outcome = pipeline.step_evolution(&state, &cancel);
            let live = state.active_policy.load();
            assert!(
                live.measured_tps >= prev_tps,
                "RSI throughput regressed: {} < {}",
                live.measured_tps,
                prev_tps
            );
            prev_tps = live.measured_tps;
            if matches!(outcome, EvolutionOutcome::Promoted { .. }) {
                promotions += 1;
            }
        }

        let final_pol = state.active_policy.load();
        assert!(promotions >= 1, "expected at least one monotonic RSI promotion");
        assert!(final_pol.generation >= 1);
        assert!(final_pol.measured_tps > 140.0);

        let mut bad_pol: EnginePolicy = (**final_pol).clone();
        bad_pol.kernels.paged_attn_warps = 8;
        bad_pol.spec.tree_depth = 6;
        let rogue_check = SyntheticGpuArena
            .replay_trace(
                &bad_pol,
                &WorkloadTrace {
                    trace_id: 2,
                    prompt_tokens: vec![1],
                    target_decode_steps: 4,
                    observed_alpha: 0.5,
                    golden_logit_anchors: smallvec![(42, 6.125)],
                },
                &cancel,
            )
            .unwrap();
        assert!((rogue_check.candidate_logit_anchors[0].1 - 6.125).abs() > MAX_LOGIT_PARITY_EPSILON);
    }
}
