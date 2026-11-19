use crate::mask::PackedTreeBatch;
use crate::tree::{build_draft_tree, DraftModelRunner, DraftTree};
use crate::verify::{verify_draft_tree, DeterministicRng, VerificationOutcome};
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

    /// Compacts the winning `accepted_kv_node_indices` from temporary tree verification scratch
    /// into the sequence's canonical KV `BlockTable`, discarding rejected sibling KV slots.
    fn commit_accepted_kv_path(
        &self,
        seq_id: u64,
        prefix_kv_len: u32,
        accepted_kv_node_indices: &[u16],
    ) -> Result<()>;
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
            let tree = build_draft_tree(
                self.drafter.as_ref(),
                req.seq_id,
                req.root_token_id,
                req.prefix_kv_len,
                req.temperature,
                spec_cfg,
            )?;
            packed.append_tree(req.seq_id, req.prefix_kv_len, &tree);
            trees.push(tree);
        }

        let all_target_logits = self.target.verify_packed_trees(&packed)?;
        let outcomes: Vec<VerificationOutcome> = {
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
