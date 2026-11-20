use crate::tree::{logits_to_probs, DraftTree};
use dreadnought_sched::VocabBitmask;
use smallvec::SmallVec;

/// Deterministic splitmix64 PRNG so RSI sandbox trace replays can reproduce exact stochastic runs.
#[derive(Clone, Debug)]
pub struct DeterministicRng {
    state: u64,
}

impl DeterministicRng {
    pub fn new(seed: u64) -> Self {
        Self {
            state: seed ^ 0x9E37_79B9_7F4A_7C15,
        }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform float in `[0.0, 1.0)`.
    #[inline]
    pub fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) * (1.0 / ((1u64 << 24) as f32))
    }

    pub fn sample_categorical(&mut self, probs: &[f32]) -> u32 {
        let r = self.next_f32();
        let mut cdf = 0.0f32;
        let mut last_nonzero = 0u32;
        for (idx, &p) in probs.iter().enumerate() {
            if p > 0.0 {
                last_nonzero = idx as u32;
                cdf += p;
                if r < cdf {
                    return idx as u32;
                }
            }
        }
        last_nonzero
    }
}

#[derive(Clone, Debug)]
pub struct VerificationOutcome {
    /// Newly generated tokens verified in a single target pass (`1..=tree_depth + 1` tokens).
    /// Includes all accepted draft tokens PLUS the guaranteed recovery/bonus token.
    pub emitted_tokens: SmallVec<[u32; 8]>,
    /// Local tree node indices (`[0, child_a, child_b, ...]`) whose KV projections are kept
    /// and compacted into the canonical sequence `BlockTable`.
    pub accepted_kv_node_indices: SmallVec<[u16; 8]>,
    /// Number of speculated draft tokens accepted (`0..=tree_depth`), fed into RSI telemetry.
    pub num_draft_accepted: usize,
}

/// Verifies a `DraftTree` directly from pre-computed per-node greedy argmax token IDs
/// (zero host logit copies when the target runner supports GPU-side argmax).
pub fn verify_draft_tree_greedy(
    tree: &DraftTree,
    greedy_tokens_per_node: &[u32],
) -> VerificationOutcome {
    assert_eq!(
        tree.len(),
        greedy_tokens_per_node.len(),
        "greedy_tokens_per_node must match DraftTree node count"
    );
    let mut emitted_tokens: SmallVec<[u32; 8]> = SmallVec::new();
    let mut accepted_kv_nodes: SmallVec<[u16; 8]> = SmallVec::new();
    accepted_kv_nodes.push(0); // Root's KV projection is always valid & committed
    let mut curr_idx: u16 = 0;
    let mut draft_accepted = 0usize;

    loop {
        let greedy_tok = greedy_tokens_per_node[curr_idx as usize];
        let matched_child = tree.nodes[curr_idx as usize]
            .children
            .iter()
            .copied()
            .find(|&c_idx| tree.nodes[c_idx as usize].token_id == greedy_tok);

        emitted_tokens.push(greedy_tok);
        match matched_child {
            Some(child_idx) => {
                draft_accepted += 1;
                accepted_kv_nodes.push(child_idx);
                curr_idx = child_idx;
            }
            None => break,
        }
    }

    VerificationOutcome {
        emitted_tokens,
        accepted_kv_node_indices: accepted_kv_nodes,
        num_draft_accepted: draft_accepted,
    }
}

/// Verifies a `DraftTree` against target model logits `[tree.len()][vocab_size]`.
pub fn verify_draft_tree(
    tree: &DraftTree,
    target_logits_per_node: &[Vec<f32>],
    temperature: f32,
    bitmask: Option<&VocabBitmask>,
    rng: &mut DeterministicRng,
) -> VerificationOutcome {
    assert_eq!(
        tree.len(),
        target_logits_per_node.len(),
        "target_logits_per_node must match DraftTree node count"
    );
    let mut emitted_tokens: SmallVec<[u32; 8]> = SmallVec::new();
    let mut accepted_kv_nodes: SmallVec<[u16; 8]> = SmallVec::new();
    accepted_kv_nodes.push(0); // Root's KV projection is always valid & committed
    let mut curr_idx: u16 = 0;
    let mut draft_accepted = 0usize;

    // --- Fast Path: Greedy Decoding (`temperature <= 1e-5`) ---
    if temperature <= 1e-5 {
        loop {
            let logits = &target_logits_per_node[curr_idx as usize];
            let active_mask = if curr_idx == 0 { bitmask } else { None };
            let greedy_tok = masked_argmax(logits, active_mask);

            let matched_child = tree.nodes[curr_idx as usize]
                .children
                .iter()
                .copied()
                .find(|&c_idx| tree.nodes[c_idx as usize].token_id == greedy_tok);

            emitted_tokens.push(greedy_tok);
            match matched_child {
                Some(child_idx) => {
                    draft_accepted += 1;
                    accepted_kv_nodes.push(child_idx);
                    curr_idx = child_idx;
                }
                None => break,
            }
        }
        return VerificationOutcome {
            emitted_tokens,
            accepted_kv_node_indices: accepted_kv_nodes,
            num_draft_accepted: draft_accepted,
        };
    }

    // --- Stochastic Path: Exact Lossless Multi-Branch Verification ---
    // Because `DraftTree` expands distinct top-k candidate children deterministically,
    // testing each distinct child `x` with probability `p_curr[x]` and conditioning
    // `p_curr` on `X != x` upon rejection yields exact zero-bias parity with `p_target`:
    //   P(emit x_m) = (1 - sum_{i<m} p(x_i)) * (p(x_m) / (1 - sum_{i<m} p(x_i))) = p(x_m).
    loop {
        let active_mask = if curr_idx == 0 { bitmask } else { None };
        let mut p_curr = masked_logits_to_probs(
            &target_logits_per_node[curr_idx as usize],
            temperature,
            active_mask,
        );
        let children = &tree.nodes[curr_idx as usize].children;
        if children.is_empty() {
            let bonus_tok = rng.sample_categorical(&p_curr);
            emitted_tokens.push(bonus_tok);
            break;
        }

        let mut remaining_mass = 1.0f32;
        let mut stepped_into_child: Option<u16> = None;
        for &child_idx in children {
            let x = tree.nodes[child_idx as usize].token_id as usize;
            let raw_p_x = p_curr[x];
            let p_cond = if remaining_mass > 1e-12 {
                (raw_p_x / remaining_mass).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let accept = if p_cond >= 1.0 - 1e-7 {
                true
            } else if p_cond <= 0.0 {
                false
            } else {
                rng.next_f32() < p_cond
            };

            if accept {
                emitted_tokens.push(x as u32);
                accepted_kv_nodes.push(child_idx);
                draft_accepted += 1;
                stepped_into_child = Some(child_idx);
                break;
            } else {
                remaining_mass = (remaining_mass - raw_p_x).max(0.0);
                p_curr[x] = 0.0;
            }
        }

        if let Some(next_node) = stepped_into_child {
            curr_idx = next_node;
        } else {
            let recovery_tok = if remaining_mass > 1e-12 {
                sample_categorical_unnormalized(rng, &p_curr, remaining_mass)
            } else {
                rng.sample_categorical(&p_curr)
            };
            emitted_tokens.push(recovery_tok);
            break;
        }
    }

    VerificationOutcome {
        emitted_tokens,
        accepted_kv_node_indices: accepted_kv_nodes,
        num_draft_accepted: draft_accepted,
    }
}

fn sample_categorical_unnormalized(
    rng: &mut DeterministicRng,
    probs: &[f32],
    total_mass: f32,
) -> u32 {
    let target = rng.next_f32() * total_mass;
    let mut cdf = 0.0f32;
    let mut last_nonzero = 0u32;
    for (idx, &p) in probs.iter().enumerate() {
        if p > 0.0 {
            last_nonzero = idx as u32;
            cdf += p;
            if target < cdf {
                return idx as u32;
            }
        }
    }
    last_nonzero
}

fn masked_argmax(logits: &[f32], mask: Option<&VocabBitmask>) -> u32 {
    let mut best_idx = 0u32;
    let mut best_val = f32::NEG_INFINITY;
    match mask {
        None => {
            for (idx, &val) in logits.iter().enumerate() {
                if val > best_val {
                    best_val = val;
                    best_idx = idx as u32;
                }
            }
        }
        Some(m) => {
            let vocab = logits.len();
            for (word_idx, &word) in m.as_words().iter().enumerate() {
                let mut w = word;
                if w == 0 {
                    continue;
                }
                let base = word_idx << 5;
                if base >= vocab {
                    break;
                }
                while w != 0 {
                    let bit = w.trailing_zeros() as usize;
                    w &= w - 1;
                    let idx = base + bit;
                    if idx >= vocab {
                        break;
                    }
                    let val = logits[idx];
                    if val > best_val {
                        best_val = val;
                        best_idx = idx as u32;
                    }
                }
            }
        }
    }
    best_idx
}

fn masked_logits_to_probs(
    logits: &[f32],
    temperature: f32,
    mask: Option<&VocabBitmask>,
) -> Vec<f32> {
    match mask {
        None => logits_to_probs(logits, temperature),
        Some(m) => {
            let vocab = logits.len();
            let mut probs = vec![0.0f32; vocab];
            if vocab == 0 {
                return probs;
            }
            if temperature <= 1e-5 {
                let best_idx = masked_argmax(logits, Some(m)) as usize;
                if best_idx < vocab && m.is_allowed(best_idx as u32) {
                    probs[best_idx] = 1.0;
                }
                return probs;
            }

            let mut max_val = f32::NEG_INFINITY;
            for (word_idx, &word) in m.as_words().iter().enumerate() {
                let mut w = word;
                if w == 0 {
                    continue;
                }
                let base = word_idx << 5;
                if base >= vocab {
                    break;
                }
                while w != 0 {
                    let bit = w.trailing_zeros() as usize;
                    w &= w - 1;
                    let idx = base + bit;
                    if idx >= vocab {
                        break;
                    }
                    let v = logits[idx];
                    if v > max_val {
                        max_val = v;
                    }
                }
            }

            if !max_val.is_finite() {
                return probs;
            }

            let inv_t = 1.0 / temperature;
            let mut sum = 0.0f32;
            for (word_idx, &word) in m.as_words().iter().enumerate() {
                let mut w = word;
                if w == 0 {
                    continue;
                }
                let base = word_idx << 5;
                if base >= vocab {
                    break;
                }
                while w != 0 {
                    let bit = w.trailing_zeros() as usize;
                    w &= w - 1;
                    let idx = base + bit;
                    if idx >= vocab {
                        break;
                    }
                    let e = ((logits[idx] - max_val) * inv_t).exp();
                    probs[idx] = e;
                    sum += e;
                }
            }

            if sum > 0.0 {
                let inv_sum = 1.0 / sum;
                for (word_idx, &word) in m.as_words().iter().enumerate() {
                    let mut w = word;
                    if w == 0 {
                        continue;
                    }
                    let base = word_idx << 5;
                    if base >= vocab {
                        break;
                    }
                    while w != 0 {
                        let bit = w.trailing_zeros() as usize;
                        w &= w - 1;
                        let idx = base + bit;
                        if idx >= vocab {
                            break;
                        }
                        probs[idx] *= inv_sum;
                    }
                }
            }
            probs
        }
    }
}
