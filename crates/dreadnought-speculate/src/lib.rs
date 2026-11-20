pub mod engine;
pub mod mask;
pub mod tree;
pub mod verify;

pub use engine::{
    SpecDecodeRequest, SpecDecodeStepResult, SpeculativeDecodeEngine, SpeculativeTelemetry,
    TargetTreeRunner,
};
pub use mask::{PackedSeqSlice, PackedTreeBatch};
pub use tree::{build_draft_tree, DraftModelRunner, DraftNode, DraftTree, MAX_TREE_NODES};
pub use verify::{
    verify_draft_tree, verify_draft_tree_greedy, DeterministicRng, VerificationOutcome,
};

#[cfg(test)]
mod tests {
    use super::*;
    use dreadnought_core::{EnginePolicy, EngineState, Result, SpeculativeConfig};
    use parking_lot::Mutex;
    use std::sync::Arc;

    #[test]
    fn test_packed_tree_mask_isolates_sibling_branches() {
        let mut tree = DraftTree::new_root(100);
        let c1 = tree.push_child(0, 101, 0.6).unwrap();
        let c2 = tree.push_child(0, 102, 0.3).unwrap();
        let c3 = tree.push_child(c1, 103, 0.8).unwrap();
        assert_eq!((c1, c2, c3), (1, 2, 3));

        let mut batch = PackedTreeBatch::with_capacity(1);
        batch.append_tree(1, 10, &tree);

        assert_eq!(batch.packed_positions, vec![10, 11, 11, 12]);
        let dense = batch.dense_local_mask(0);
        let can_attend = |from: usize, to: usize| dense[from * 4 + to];

        assert!(can_attend(3, 0));
        assert!(can_attend(3, 1));
        assert!(!can_attend(3, 2));
        assert!(can_attend(3, 3));

        assert!(can_attend(2, 0));
        assert!(!can_attend(2, 1));
        assert!(can_attend(2, 2));
    }

    struct BranchingMockDrafter;
    impl DraftModelRunner for BranchingMockDrafter {
        fn forward_draft_frontier(
            &self,
            _seq_id: u64,
            frontier: &[(u16, u32, u32)],
        ) -> Result<Vec<Vec<f32>>> {
            let mut out = Vec::with_capacity(frontier.len());
            for &(_, tok, _) in frontier {
                let mut logits = vec![-10.0f32; 8];
                match tok {
                    0 => {
                        logits[1] = 3.0;
                        logits[2] = 2.6;
                    }
                    2 => {
                        logits[3] = 4.0;
                    }
                    3 => {
                        logits[4] = 4.0;
                    }
                    _ => {
                        logits[5] = 4.0;
                    }
                }
                out.push(logits);
            }
            Ok(out)
        }
    }

    struct BranchingMockTarget {
        committed: Mutex<Vec<u16>>,
    }
    impl TargetTreeRunner for BranchingMockTarget {
        fn verify_packed_trees(&self, packed: &PackedTreeBatch) -> Result<Vec<Vec<f32>>> {
            let mut out = Vec::with_capacity(packed.packed_tokens.len());
            for &tok in &packed.packed_tokens {
                let mut logits = vec![-10.0f32; 8];
                let next_truth = match tok {
                    0 => 2,
                    2 => 3,
                    3 => 4,
                    4 => 7,
                    _ => 6,
                };
                logits[next_truth] = 10.0;
                out.push(logits);
            }
            Ok(out)
        }

        fn commit_accepted_kv_path(
            &self,
            _seq_id: u64,
            _prefix_kv_len: u32,
            accepted_kv_node_indices: &[u16],
        ) -> Result<()> {
            *self.committed.lock() = accepted_kv_node_indices.to_vec();
            Ok(())
        }
    }

    #[test]
    fn test_secondary_branch_rescue_emits_four_tokens_in_one_target_pass() {
        let policy = EnginePolicy {
            spec: SpeculativeConfig {
                enabled: true,
                tree_depth: 3,
                branch_width: 2,
                draft_confidence_floor: 0.15,
            },
            ..Default::default()
        };
        let state = Arc::new(EngineState::new(policy));
        let drafter = Arc::new(BranchingMockDrafter);
        let target = Arc::new(BranchingMockTarget {
            committed: Mutex::new(Vec::new()),
        });
        let engine = SpeculativeDecodeEngine::new(drafter, target.clone(), state, 42);

        let res = engine
            .step_decode_batch(&[SpecDecodeRequest {
                seq_id: 99,
                root_token_id: 0,
                prefix_kv_len: 16,
                temperature: 0.5,
                bitmask: None,
            }])
            .unwrap();

        assert_eq!(res[0].emitted_tokens.as_slice(), &[2, 3, 4, 7]);
        assert_eq!(res[0].draft_accepted, 3);
        assert_eq!(target.committed.lock().len(), 4);
        assert!(!target.committed.lock().contains(&1));
        assert_eq!(engine.telemetry().mean_tokens_per_step(), 4.0);
    }

    #[test]
    fn test_stochastic_multi_branch_rejection_sampling_is_mathematically_lossless() {
        let draft_logits = vec![2.2f32, 1.5, 0.1, -0.5];
        let target_logits = vec![-0.4f32, 0.3, 1.8, 1.2];
        let true_target_probs = tree::logits_to_probs(&target_logits, 1.0);
        let draft_probs = tree::logits_to_probs(&draft_logits, 1.0);

        let mut tree = DraftTree::new_root(0);
        tree.push_child(0, 0, draft_probs[0]);
        tree.push_child(0, 1, draft_probs[1]);
        tree.record_parent_dist(0, draft_probs);

        let all_target_logits = vec![
            target_logits.clone(),
            target_logits.clone(),
            target_logits.clone(),
        ];
        let trials = 25_000usize;
        let mut counts = [0usize; 4];
        let mut rng = DeterministicRng::new(20_261_118);
        for _ in 0..trials {
            let out = verify_draft_tree(&tree, &all_target_logits, 1.0, None, &mut rng);
            let first_emitted = out.emitted_tokens[0] as usize;
            counts[first_emitted] += 1;
        }

        let mut tvd = 0.0f32;
        for i in 0..4 {
            let empirical = (counts[i] as f32) / (trials as f32);
            tvd += 0.5 * (empirical - true_target_probs[i]).abs();
        }
        assert!(
            tvd < 0.012,
            "Speculative rejection sampler drifted from true target distribution: TVD = {tvd}"
        );
    }
}
