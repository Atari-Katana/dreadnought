use crate::mask::PackedTreeBatch;
use crate::tree::{build_draft_tree, DraftModelRunner, DraftTree};
use crate::verify::{
    verify_draft_tree, verify_draft_tree_greedy, DeterministicRng, VerificationOutcome,
};
use dreadnought_core::{EngineState, Result};
use dreadnought_sched::VocabBitmask;
use parking_lot::Mutex;
use smallvec::SmallVec;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

/// Target LLM interface capable of single-pass tree verification + KV path compaction.
pub trait TargetTreeRunner: Send + Sync {
    /// Executes a single target forward pass over `packed`, returning raw logits
    /// `[total_packed_nodes][vocab_size]` across all packed trees in the batch.
    fn verify_packed_trees(&self, packed: &PackedTreeBatch) -> Result<Vec<Vec<f32>>>;

    /// Executes a single target forward pass over `packed`, returning per-node greedy
    /// argmax token IDs `[total_packed_nodes]` directly (allowing GPU backends to run
    /// on-device argmax and avoid copying full-vocab logits over PCIe).
    fn verify_packed_trees_greedy(&self, packed: &PackedTreeBatch) -> Result<Vec<u32>> {
        let logits_batch = self.verify_packed_trees(packed)?;
        Ok(logits_batch
            .iter()
            .map(|logits| {
                let mut best_idx = 0u32;
                let mut best_val = f32::NEG_INFINITY;
                for (idx, &val) in logits.iter().enumerate() {
                    if val > best_val {
                        best_val = val;
                        best_idx = idx as u32;
                    }
                }
                best_idx
            })
            .collect())
    }

    /// Compacts the winning `accepted_kv_node_indices` from temporary tree verification scratch
    /// into the sequence's canonical KV `BlockTable`, discarding rejected sibling KV slots.
    fn commit_accepted_kv_path(
        &self,
        seq_id: u64,
        prefix_kv_len: u32,
        accepted_kv_node_indices: &[u16],
    ) -> Result<()>;

    /// Fast-path contiguous prefill for `[start_pos .. start_pos + tokens.len())`.
    /// Computes and returns logits ONLY for the final token when `return_last_logits` is true
    /// (allowing backends to skip the LM head and D2D state snapshots on intermediate tokens).
    fn prefill_tokens(
        &self,
        seq_id: u64,
        start_pos: u32,
        tokens: &[u32],
        return_last_logits: bool,
    ) -> Result<Option<Vec<f32>>> {
        let mut last_logits = None;
        for (offset, &tok) in tokens.iter().enumerate() {
            let pos = start_pos + offset as u32;
            let dt = DraftTree::new_root(tok);
            let mut pb = PackedTreeBatch::with_capacity(1);
            pb.append_tree(seq_id, pos, &dt);
            let mut logits_vec = self.verify_packed_trees(&pb)?;
            self.commit_accepted_kv_path(seq_id, pos, &[0])?;
            if return_last_logits && offset + 1 == tokens.len() {
                last_logits = logits_vec.pop();
            }
        }
        Ok(last_logits)
    }

    /// Fast-path contiguous prefill for `[start_pos .. start_pos + tokens.len())` returning
    /// only the final token's greedy argmax token ID (avoiding full-vocab logit copies).
    fn prefill_tokens_greedy(
        &self,
        seq_id: u64,
        start_pos: u32,
        tokens: &[u32],
    ) -> Result<u32> {
        let logits = self
            .prefill_tokens(seq_id, start_pos, tokens, true)?
            .unwrap_or_default();
        let mut best_idx = 0u32;
        let mut best_val = f32::NEG_INFINITY;
        for (idx, &val) in logits.iter().enumerate() {
            if val > best_val {
                best_val = val;
                best_idx = idx as u32;
            }
        }
        Ok(best_idx)
    }

    /// Reclaims or recycles per-sequence device state (KV cache, SSM recurrent state) for
    /// sequences no longer present in `active_seq_ids`. Default is a no-op.
    fn retain_active_sequences(&self, active_seq_ids: &[u64]) {
        let _ = active_seq_ids;
    }
}

/// Lock-free rolling telemetry counters read by `dreadnought-rsi` and `dreadnought-warden`.
#[derive(Default)]
pub struct SpeculativeTelemetry {
    pub total_verify_steps: AtomicU64,
    pub total_draft_proposed_depth: AtomicU64,
    pub total_draft_accepted: AtomicU64,
    pub total_emitted_tokens: AtomicU64,
}

impl SpeculativeTelemetry {
    /// Mean accepted tokens per single target forward pass (>= 1.0; ideal range `2.1 - 3.8`).
    pub fn mean_tokens_per_step(&self) -> f64 {
        let steps = self.total_verify_steps.load(Ordering::Relaxed);
        if steps == 0 {
            return 1.0;
        }
        (self.total_emitted_tokens.load(Ordering::Relaxed) as f64) / (steps as f64)
    }

    /// Rolling depth-acceptance ratio in `[0.0, 1.0]`.
    pub fn acceptance_rate_alpha(&self) -> f64 {
        let proposed = self.total_draft_proposed_depth.load(Ordering::Relaxed);
        if proposed == 0 {
            return 0.0;
        }
        (self.total_draft_accepted.load(Ordering::Relaxed) as f64) / (proposed as f64)
    }
}

pub struct SpecDecodeRequest<'a> {
    pub seq_id: u64,
    pub root_token_id: u32,
    pub prefix_kv_len: u32,
    pub temperature: f32,
    pub bitmask: Option<&'a VocabBitmask>,
}

pub struct SpecDecodeStepResult {
    pub seq_id: u64,
    pub emitted_tokens: SmallVec<[u32; 8]>,
    pub draft_accepted: usize,
}

pub struct SpeculativeDecodeEngine<D: DraftModelRunner, T: TargetTreeRunner> {
    drafter: Arc<D>,
    target: Arc<T>,
    engine_state: Arc<EngineState>,
    telemetry: Arc<SpeculativeTelemetry>,
    rng: Mutex<DeterministicRng>,
}

impl<D: DraftModelRunner, T: TargetTreeRunner> SpeculativeDecodeEngine<D, T> {
    pub fn new(
        drafter: Arc<D>,
        target: Arc<T>,
        engine_state: Arc<EngineState>,
        seed: u64,
    ) -> Self {
        Self {
            drafter,
            target,
            engine_state,
            telemetry: Arc::new(SpeculativeTelemetry::default()),
            rng: Mutex::new(DeterministicRng::new(seed)),
        }
    }

    #[inline]
    pub fn telemetry(&self) -> &Arc<SpeculativeTelemetry> {
        &self.telemetry
    }

    #[inline]
    pub fn target(&self) -> &Arc<T> {
        &self.target
    }

    #[inline]
    pub fn drafter(&self) -> &Arc<D> {
        &self.drafter
    }

    #[inline]
    pub fn is_spec_enabled(&self) -> bool {
        self.engine_state.active_policy.load().spec.enabled
    }

    /// Executes a full multi-sequence speculative decode step.
    pub fn step_decode_batch(
        &self,
        requests: &[SpecDecodeRequest<'_>],
    ) -> Result<Vec<SpecDecodeStepResult>> {
        if requests.is_empty() {
            return Ok(Vec::new());
        }
        let live_policy = self.engine_state.active_policy.load();
        let spec_cfg = &live_policy.spec;

        let mut trees: Vec<DraftTree> = Vec::with_capacity(requests.len());
        let mut packed = PackedTreeBatch::with_capacity(requests.len());

        for req in requests {
            let tree = if req.bitmask.is_some() {
                // Constrained FSM grammar transitions must advance 1 token per step.
                DraftTree::new_root(req.root_token_id)
            } else {
                build_draft_tree(
                    self.drafter.as_ref(),
                    req.seq_id,
                    req.root_token_id,
                    req.prefix_kv_len,
                    req.temperature,
                    spec_cfg,
                )?
            };
            packed.append_tree(req.seq_id, req.prefix_kv_len, &tree);
            trees.push(tree);
        }

        let all_greedy_unmasked = requests
            .iter()
            .all(|req| req.temperature <= 1e-5 && req.bitmask.is_none());

        let outcomes: Vec<VerificationOutcome> = if all_greedy_unmasked {
            let all_greedy_tokens = self.target.verify_packed_trees_greedy(&packed)?;
            trees
                .iter()
                .enumerate()
                .map(|(idx, tree)| {
                    let slice = &packed.slices[idx];
                    let start = slice.token_offset as usize;
                    let end = start + (slice.num_nodes as usize);
                    verify_draft_tree_greedy(tree, &all_greedy_tokens[start..end])
                })
                .collect()
        } else {
            let all_target_logits = self.target.verify_packed_trees(&packed)?;
            let mut rng = self.rng.lock();
            requests
                .iter()
                .zip(trees.iter())
                .enumerate()
                .map(|(idx, (req, tree))| {
                    let slice = &packed.slices[idx];
                    let start = slice.token_offset as usize;
                    let end = start + (slice.num_nodes as usize);
                    let node_logits = &all_target_logits[start..end];

                    verify_draft_tree(
                        tree,
                        node_logits,
                        req.temperature,
                        req.bitmask,
                        &mut rng,
                    )
                })
                .collect()
        };

        let mut results = Vec::with_capacity(requests.len());
        for ((req, tree), outcome) in requests.iter().zip(trees.iter()).zip(outcomes) {
            self.target.commit_accepted_kv_path(
                req.seq_id,
                req.prefix_kv_len,
                &outcome.accepted_kv_node_indices,
            )?;

            if spec_cfg.enabled {
                let mut accepted_toks: SmallVec<[u32; 8]> = SmallVec::new();
                for &node_idx in &outcome.accepted_kv_node_indices {
                    if let Some(node) = tree.nodes.get(node_idx as usize) {
                        accepted_toks.push(node.token_id);
                    }
                }
                self.drafter.commit_draft_tokens(
                    req.seq_id,
                    req.prefix_kv_len,
                    &accepted_toks,
                )?;
            }

            let max_depth_in_tree = tree
                .nodes
                .iter()
                .map(|n| n.depth as u64)
                .max()
                .unwrap_or(0);
            self.telemetry
                .total_verify_steps
                .fetch_add(1, Ordering::Relaxed);
            self.telemetry
                .total_draft_proposed_depth
                .fetch_add(max_depth_in_tree, Ordering::Relaxed);
            self.telemetry
                .total_draft_accepted
                .fetch_add(outcome.num_draft_accepted as u64, Ordering::Relaxed);
            self.telemetry
                .total_emitted_tokens
                .fetch_add(outcome.emitted_tokens.len() as u64, Ordering::Relaxed);

            results.push(SpecDecodeStepResult {
                seq_id: req.seq_id,
                emitted_tokens: outcome.emitted_tokens,
                draft_accepted: outcome.num_draft_accepted,
            });
        }
        Ok(results)
    }
}
