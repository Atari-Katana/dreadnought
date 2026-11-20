use dreadnought_core::SpeculativeConfig;
use smallvec::SmallVec;

/// Maximum nodes in a single sequence's draft tree (fits in a single `u64` causal bitmask).
pub const MAX_TREE_NODES: usize = 64;

#[derive(Clone, Debug)]
pub struct DraftNode {
    /// Arena index (`0` is always the verified root token entering the decode step).
    pub node_idx: u16,
    /// Parent arena index (`None` only for root `0`).
    pub parent_idx: Option<u16>,
    /// Token ID represented at this node.
    pub token_id: u32,
    /// Depth from root (`0` for root, `1..=tree_depth` for speculated tokens).
    pub depth: u16,
    /// Draft model conditional probability q(x | ancestors) at its parent step.
    pub draft_prob: f32,
    /// Cumulative path confidence from root, used to prune weak branches early.
    pub cumulative_prob: f32,
    /// Outgoing Arena indices of speculated child candidates ordered by descending `draft_prob`.
    pub children: SmallVec<[u16; 4]>,
}

/// Contiguous arena representing a single sequence's speculative token tree.
#[derive(Clone, Debug)]
pub struct DraftTree {
    pub nodes: SmallVec<[DraftNode; 32]>,
    /// Full normalized draft distributions q(. | node) stored ONLY for expanded
    /// internal nodes `(node_idx, probs)`—required for lossless multi-branch residual resampling.
    pub parent_draft_dists: Vec<(u16, Vec<f32>)>,
}

impl DraftTree {
    pub fn new_root(root_token_id: u32) -> Self {
        let mut nodes = SmallVec::new();
        nodes.push(DraftNode {
            node_idx: 0,
            parent_idx: None,
            token_id: root_token_id,
            depth: 0,
            draft_prob: 1.0,
            cumulative_prob: 1.0,
            children: SmallVec::new(),
        });
        Self {
            nodes,
            parent_draft_dists: Vec::new(),
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    #[inline]
    pub fn is_trivial(&self) -> bool {
        self.nodes.len() <= 1
    }

    /// Appends a child candidate under `parent_idx` if `MAX_TREE_NODES` allows.
    pub fn push_child(
        &mut self,
        parent_idx: u16,
        token_id: u32,
        draft_prob: f32,
    ) -> Option<u16> {
        if self.nodes.len() >= MAX_TREE_NODES {
            return None;
        }
        let next_idx = self.nodes.len() as u16;
        let (parent_depth, parent_cum) = {
            let p = &self.nodes[parent_idx as usize];
            (p.depth, p.cumulative_prob)
        };
        self.nodes.push(DraftNode {
            node_idx: next_idx,
            parent_idx: Some(parent_idx),
            token_id,
            depth: parent_depth + 1,
            draft_prob,
            cumulative_prob: parent_cum * draft_prob,
            children: SmallVec::new(),
        });
        self.nodes[parent_idx as usize].children.push(next_idx);
        Some(next_idx)
    }

    pub fn record_parent_dist(&mut self, parent_idx: u16, probs: Vec<f32>) {
        self.parent_draft_dists.push((parent_idx, probs));
    }

    pub fn draft_dist_for(&self, parent_idx: u16) -> Option<&[f32]> {
        self.parent_draft_dists
            .iter()
            .find(|(idx, _)| *idx == parent_idx)
            .map(|(_, dist)| dist.as_slice())
    }
}

/// Hardware-agnostic interface for the lightweight co-resident draft model (e.g. 0.5B-1.5B Q8_0).
pub trait DraftModelRunner: Send + Sync {
    /// Given a frontier of `(node_idx, token_id, abs_rope_pos)` sharing a sequence context,
    /// returns raw unnormalized logits `[frontier.len()][vocab_size]`.
    fn forward_draft_frontier(
        &self,
        seq_id: u64,
        frontier: &[(u16, u32, u32)],
    ) -> dreadnought_core::Result<Vec<Vec<f32>>>;

    /// Single-token greedy draft step returning the argmax token ID directly, allowing
    /// GPU backends to run on-device argmax without copying full-vocab logits to host.
    fn forward_draft_greedy_token(
        &self,
        seq_id: u64,
        node_idx: u16,
        token_id: u32,
        pos: u32,
    ) -> dreadnought_core::Result<u32> {
        let batch = self.forward_draft_frontier(seq_id, &[(node_idx, token_id, pos)])?;
        let Some(logits) = batch.first() else {
            return Ok(0);
        };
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

    /// Prefills the draft model's KV/SSM state with prompt tokens `[start_pos .. start_pos + tokens.len())`
    /// without computing logits. Default is a no-op for stateless/mock drafters.
    fn prefill_draft_tokens(
        &self,
        seq_id: u64,
        start_pos: u32,
        tokens: &[u32],
    ) -> dreadnought_core::Result<()> {
        let _ = (seq_id, start_pos, tokens);
        Ok(())
    }

    /// Commits the exact target-accepted tokens `[prefix_kv_len .. prefix_kv_len + accepted_tokens.len())`
    /// into the draft model's canonical KV/SSM state so draft stays synchronized with target.
    fn commit_draft_tokens(
        &self,
        seq_id: u64,
        prefix_kv_len: u32,
        accepted_tokens: &[u32],
    ) -> dreadnought_core::Result<()> {
        let _ = (seq_id, prefix_kv_len, accepted_tokens);
        Ok(())
    }

    /// Reclaims or recycles per-sequence draft state for finished sequences. Default is a no-op.
    fn retain_active_draft_sequences(&self, active_seq_ids: &[u64]) {
        let _ = active_seq_ids;
    }
}

/// Builds a breadth-first speculative token tree governed by live RSI `SpeculativeConfig`.
pub fn build_draft_tree<D: DraftModelRunner>(
    drafter: &D,
    seq_id: u64,
    root_token_id: u32,
    root_pos: u32,
    temperature: f32,
    spec_cfg: &SpeculativeConfig,
) -> dreadnought_core::Result<DraftTree> {
    let mut tree = DraftTree::new_root(root_token_id);
    if !spec_cfg.enabled || spec_cfg.tree_depth == 0 || spec_cfg.branch_width == 0 {
        return Ok(tree);
    }
    let width = spec_cfg.branch_width.max(1);
    let mut frontier: SmallVec<[(u16, u32, u32); 16]> = SmallVec::new();
    frontier.push((0, root_token_id, root_pos));

    let greedy = temperature <= 1e-5;
    let inv_t = if greedy { 0.0 } else { 1.0 / temperature };

    for _depth in 0..spec_cfg.tree_depth {
        if frontier.is_empty() || tree.len() >= MAX_TREE_NODES {
            break;
        }
        if greedy && frontier.len() == 1 {
            let (parent_idx, tok_id, parent_pos) = frontier[0];
            let parent_cum = tree.nodes[parent_idx as usize].cumulative_prob;
            let allow = parent_idx == 0 || parent_cum >= spec_cfg.draft_confidence_floor;
            let mut next_frontier: SmallVec<[(u16, u32, u32); 16]> = SmallVec::new();
            if allow {
                let best_idx =
                    drafter.forward_draft_greedy_token(seq_id, parent_idx, tok_id, parent_pos)?;
                if let Some(child_idx) = tree.push_child(parent_idx, best_idx, 1.0) {
                    next_frontier.push((child_idx, best_idx, parent_pos + 1));
                }
            }
            frontier = next_frontier;
            continue;
        }
        let logits_batch = drafter.forward_draft_frontier(seq_id, &frontier)?;
        let mut next_frontier: SmallVec<[(u16, u32, u32); 16]> = SmallVec::new();

        for ((parent_idx, _, parent_pos), logits) in frontier.iter().copied().zip(logits_batch) {
            if tree.len() >= MAX_TREE_NODES {
                break;
            }
            if logits.is_empty() {
                continue;
            }
            let parent_cum = tree.nodes[parent_idx as usize].cumulative_prob;

            if greedy {
                let mut best_idx = 0u32;
                let mut best_val = logits[0];
                for (idx, &val) in logits.iter().enumerate().skip(1) {
                    if val > best_val {
                        best_val = val;
                        best_idx = idx as u32;
                    }
                }
                let allow = parent_idx == 0 || parent_cum >= spec_cfg.draft_confidence_floor;
                if allow {
                    if let Some(child_idx) = tree.push_child(parent_idx, best_idx, 1.0) {
                        next_frontier.push((child_idx, best_idx, parent_pos + 1));
                    }
                }
                continue;
            }

            let mut max_logit = f32::NEG_INFINITY;
            let mut sum_exp = 0.0f32;
            let mut top_k: SmallVec<[(u32, f32); 8]> = SmallVec::new();

            for (idx, &l) in logits.iter().enumerate() {
                if !l.is_finite() {
                    continue;
                }
                if l > max_logit {
                    if max_logit.is_finite() {
                        sum_exp *= ((max_logit - l) * inv_t).exp();
                    }
                    max_logit = l;
                    sum_exp += 1.0;
                } else {
                    sum_exp += ((l - max_logit) * inv_t).exp();
                }

                if top_k.len() < width || l > top_k[top_k.len() - 1].1 {
                    if top_k.len() == width {
                        top_k.pop();
                    }
                    let mut pos = top_k.len();
                    while pos > 0 && l > top_k[pos - 1].1 {
                        pos -= 1;
                    }
                    top_k.insert(pos, (idx as u32, l));
                }
            }

            if sum_exp > 0.0 {
                let inv_sum = 1.0 / sum_exp;
                for (cand_rank, (tok_id, logit)) in top_k.into_iter().enumerate() {
                    let prob = ((logit - max_logit) * inv_t).exp() * inv_sum;
                    if prob <= 0.0 {
                        continue;
                    }
                    let projected_cum = parent_cum * prob;
                    let allow = (parent_idx == 0 && cand_rank == 0)
                        || projected_cum >= spec_cfg.draft_confidence_floor;
                    if !allow {
                        continue;
                    }
                    if let Some(child_idx) = tree.push_child(parent_idx, tok_id, prob) {
                        next_frontier.push((child_idx, tok_id, parent_pos + 1));
                    }
                }
            }
        }
        frontier = next_frontier;
    }
    Ok(tree)
}

/// Numerically stable softmax (or one-hot argmax when `temperature <= 1e-5`).
pub fn logits_to_probs(logits: &[f32], temperature: f32) -> Vec<f32> {
    if temperature <= 1e-5 {
        let mut out = vec![0.0f32; logits.len()];
        if let Some((best_idx, _)) = logits
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
        {
            out[best_idx] = 1.0;
        }
        return out;
    }
    let inv_t = 1.0 / temperature;
    let max_logit = logits
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max);
    let mut probs = Vec::with_capacity(logits.len());
    let mut sum = 0.0f32;
    for &l in logits {
        let e = ((l - max_logit) * inv_t).exp();
        probs.push(e);
        sum += e;
    }
    let inv_sum = if sum > 0.0 { 1.0 / sum } else { 0.0 };
    for p in &mut probs {
        *p *= inv_sum;
    }
    probs
}
