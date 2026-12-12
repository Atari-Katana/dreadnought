//! 64-token prefix block chained lookup hashing, machine CacheCostModel, and TapPlanner
//! (`prefix_cache/{block_hash,cost,tap_planner}.{h,cpp}`).

use crate::error::{RuntimeError, RuntimeResult};

pub const K_BLOCK_TOKENS: usize = 64;
pub const K_ROOT_LOOKUP_HASH: u64 = 0x6e69_6e66_6572_2d68u64;
pub const K_MINIMUM_TAP_SEPARATION: u32 = 64;
pub const K_MINIMUM_FORWARD_TOKENS: u32 = 16;

fn absorb(mut state: u64, word: u64) -> u64 {
    state ^= word;
    state = state.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    state ^ (state >> 29)
}

/// Computes chained 64-bit lookup hash matching `block_hash.cpp`.
pub fn block_lookup_hash(parent_hash: u64, block_tokens: &[i32], extra: u64) -> u64 {
    let fin = |mut v: u64| -> u64 {
        v ^= v >> 30;
        v = v.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        v ^= v >> 27;
        v = v.wrapping_mul(0x94d0_49bb_1331_11eb);
        v ^ (v >> 31)
    };
    let mut state = absorb(fin(parent_hash), extra);
    let mut chunks = block_tokens.chunks_exact(2);
    for pair in &mut chunks {
        let word = u64::from(pair[0] as u32) | (u64::from(pair[1] as u32) << 32);
        state = absorb(state, word);
    }
    if let Some(&rem) = chunks.remainder().first() {
        state = absorb(state, u64::from(rem as u32));
    }
    fin(absorb(state, block_tokens.len() as u64))
}

pub fn block_lookup_hashes(tokens: &[i32], extras: &[u64]) -> RuntimeResult<Vec<u64>> {
    let blocks = tokens.len() / K_BLOCK_TOKENS;
    if !extras.is_empty() && extras.len() < blocks {
        return Err(RuntimeError::InvalidOptions(
            "prefix cache block extras do not cover every full block".into(),
        ));
    }
    let mut out = Vec::with_capacity(blocks);
    let mut parent = K_ROOT_LOOKUP_HASH;
    for b in 0..blocks {
        let extra = if extras.is_empty() { 0 } else { extras[b] };
        parent = block_lookup_hash(
            parent,
            &tokens[b * K_BLOCK_TOKENS..(b + 1) * K_BLOCK_TOKENS],
            extra,
        );
        out.push(parent);
    }
    Ok(out)
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CacheCostModel {
    pub chunk_seconds: f64,
    pub chunk_tokens: u32,
    pub token_seconds: f64,
    pub attention_pair_seconds: f64,
    pub h2d_bytes_per_second: f64,
    pub transfer_batch_seconds: f64,
    pub ssd_bytes_per_second: f64,
    pub ssd_batch_seconds: f64,
    pub call_route_fraction: f64,
}

impl Default for CacheCostModel {
    fn default() -> Self {
        let rt = &infernix_core::tuning::active_tuning().runtime;
        Self {
            chunk_seconds: 0.0,
            chunk_tokens: rt.prefix_cost_chunk_tokens,
            token_seconds: rt.prefix_cost_token_seconds,
            attention_pair_seconds: 0.0,
            h2d_bytes_per_second: rt.prefix_cost_h2d_bps,
            transfer_batch_seconds: rt.prefix_cost_transfer_batch_s,
            ssd_bytes_per_second: rt.prefix_cost_ssd_bps,
            ssd_batch_seconds: rt.prefix_cost_ssd_batch_s,
            call_route_fraction: 0.0,
        }
    }
}

impl CacheCostModel {
    pub fn call_seconds(&self, tokens: u32) -> f64 {
        if tokens == 0 {
            return 0.0;
        }
        if self.call_route_fraction <= 0.0 {
            return self.chunk_seconds;
        }
        let rho = self.call_route_fraction.min(1.0);
        if rho >= 1.0 {
            return self.chunk_seconds;
        }
        -self.chunk_seconds * (f64::from(tokens) * (-rho).ln_1p()).exp_m1()
    }

    pub fn prefill_seconds(&self, base: u32, tokens: u32) -> f64 {
        if tokens == 0 {
            return 0.0;
        }
        let s = f64::from(tokens);
        let pairs = f64::from(base) * s + s * (s + 1.0) / 2.0;
        let chunk = self.chunk_tokens.max(1);
        let calls = if self.call_route_fraction <= 0.0 {
            f64::from(tokens.div_ceil(chunk)) * self.chunk_seconds
        } else {
            f64::from(tokens / chunk) * self.call_seconds(chunk) + self.call_seconds(tokens % chunk)
        };
        calls + s * self.token_seconds + pairs * self.attention_pair_seconds
    }

    pub fn restore_seconds(&self, bytes: u64) -> f64 {
        if bytes == 0 {
            return 0.0;
        }
        self.transfer_batch_seconds + (bytes as f64) / self.h2d_bytes_per_second
    }

    pub fn ssd_seconds(&self, bytes: u64) -> f64 {
        if bytes == 0 {
            return 0.0;
        }
        self.ssd_batch_seconds + (bytes as f64) / self.ssd_bytes_per_second
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TapHintKind {
    Explicit,
    GenerationOpener,
    Structural,
    Automatic,
    MessageBoundary,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TapHint {
    pub position: u32,
    pub kind: TapHintKind,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TapExclusion {
    pub begin: u32,
    pub end: u32,
}

pub fn media_exclusion(begin: u32, end: u32) -> TapExclusion {
    let b = K_BLOCK_TOKENS as u32;
    let block_end = (begin / b + 1) * b;
    TapExclusion {
        begin,
        end: end.max(block_end),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TapPlacement {
    Exact,
    Flexible,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlannedTap {
    pub position: u32,
    pub placement: TapPlacement,
    pub boundary: bool,
    pub forward: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TapPlannerConfig {
    pub max_new_taps: u32,
    pub ladder_tokens: u32,
    pub min_gap_tokens: u32,
}

impl Default for TapPlannerConfig {
    fn default() -> Self {
        let rt = &infernix_core::tuning::active_tuning().runtime;
        Self {
            max_new_taps: rt.prefix_tap_max_new,
            ladder_tokens: rt.prefix_tap_ladder_tokens,
            min_gap_tokens: rt.prefix_tap_min_gap_tokens,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Priority {
    Explicit,
    GenerationOpener,
    Structural,
    PromptTail,
    Ladder,
}

#[derive(Clone, Copy)]
struct Candidate {
    position: u32,
    priority: Priority,
    shared: bool,
    opener: bool,
}

fn outside_exclusions(mut pos: u32, exclusions: &[TapExclusion]) -> u32 {
    let mut moved = true;
    while moved && pos != 0 {
        moved = false;
        for span in exclusions {
            if span.begin < pos && pos < span.end {
                pos = span.begin;
                moved = true;
            }
        }
    }
    pos
}

/// Plans optimal snapshot tap positions matching `tap_planner.cpp`.
pub fn plan_taps(
    prompt_tokens: u32,
    base: u32,
    hints: &[TapHint],
    existing_frontiers: &[u32],
    exclusions: &[TapExclusion],
    config: TapPlannerConfig,
    opener_near_base: bool,
) -> Vec<PlannedTap> {
    if prompt_tokens < 2 || config.max_new_taps == 0 {
        return Vec::new();
    }
    let last = prompt_tokens - 1;
    let mut candidates = Vec::new();
    let mut boundaries = Vec::new();
    for &h in hints {
        match h.kind {
            TapHintKind::Explicit => candidates.push(Candidate {
                position: h.position,
                priority: Priority::Explicit,
                shared: true,
                opener: false,
            }),
            TapHintKind::GenerationOpener => candidates.push(Candidate {
                position: h.position,
                priority: Priority::GenerationOpener,
                shared: false,
                opener: true,
            }),
            TapHintKind::Structural => candidates.push(Candidate {
                position: h.position,
                priority: Priority::Structural,
                shared: true,
                opener: false,
            }),
            TapHintKind::Automatic => candidates.push(Candidate {
                position: h.position,
                priority: Priority::Structural,
                shared: false,
                opener: false,
            }),
            TapHintKind::MessageBoundary => boundaries.push(h.position),
        }
    }
    candidates.push(Candidate {
        position: last,
        priority: Priority::PromptTail,
        shared: false,
        opener: false,
    });
    boundaries.sort_unstable();

    if config.ladder_tokens != 0 {
        let mut reach = u64::from(config.ladder_tokens);
        while reach < u64::from(prompt_tokens) {
            let target = prompt_tokens - reach as u32;
            if target <= base {
                break;
            }
            let pos = match boundaries.partition_point(|&b| b <= target) {
                idx if idx > 0
                    && boundaries[idx - 1] > base
                    && target - boundaries[idx - 1]
                        < config.min_gap_tokens.max(K_MINIMUM_TAP_SEPARATION) =>
                {
                    boundaries[idx - 1]
                }
                _ => target,
            };
            candidates.push(Candidate {
                position: pos,
                priority: Priority::Ladder,
                shared: false,
                opener: false,
            });
            reach *= 2;
        }
    }

    for c in &mut candidates {
        c.position = outside_exclusions(c.position.min(last), exclusions);
    }

    // Cluster nearby semantic boundaries (< 64 tokens apart).
    let mut semantic: Vec<usize> = candidates
        .iter()
        .enumerate()
        .filter(|(_, c)| {
            c.priority == Priority::GenerationOpener || c.priority == Priority::Structural
        })
        .map(|(i, _)| i)
        .collect();
    semantic.sort_by_key(|&i| candidates[i].position);
    let mut dropped = vec![false; candidates.len()];
    let mut kept: Option<usize> = None;
    for idx in semantic {
        let forward_alone = opener_near_base
            && candidates[idx].opener
            && kept.is_some_and(|k| candidates[k].position <= base);
        if let Some(k) = kept
            && !forward_alone
            && candidates[idx].position - candidates[k].position < K_MINIMUM_TAP_SEPARATION
        {
            dropped[idx] = true;
            candidates[k].shared |= candidates[idx].shared;
            candidates[k].opener |= candidates[idx].opener;
        } else {
            kept = Some(idx);
        }
    }
    let mut clustered: Vec<Candidate> = candidates
        .into_iter()
        .enumerate()
        .filter_map(|(i, c)| (!dropped[i]).then_some(c))
        .collect();
    clustered.sort_by(|a, b| {
        a.priority
            .cmp(&b.priority)
            .then_with(|| b.position.cmp(&a.position))
    });

    let mut accepted: Vec<PlannedTap> = Vec::new();
    for cand in clustered {
        if accepted.len() >= config.max_new_taps as usize {
            break;
        }
        let pos = cand.position;
        if pos <= base || pos == 0 || pos > last {
            continue;
        }
        if accepted.iter().any(|t| t.position == pos) || existing_frontiers.contains(&pos) {
            continue;
        }
        let forward = opener_near_base && cand.opener && pos - base >= K_MINIMUM_FORWARD_TOKENS;
        if cand.priority == Priority::Ladder {
            let sep = config.min_gap_tokens.max(K_MINIMUM_TAP_SEPARATION);
            if accepted.iter().any(|t| t.position.abs_diff(pos) < sep)
                || existing_frontiers.iter().any(|&o| o.abs_diff(pos) < sep)
                || pos.abs_diff(base) < sep
            {
                continue;
            }
        } else if cand.priority != Priority::Explicit {
            let covered = |other: u32| other <= pos && pos - other < K_MINIMUM_TAP_SEPARATION;
            let cov_ex = |other: u32| !(forward && other <= base) && covered(other);
            if accepted.iter().any(|t| covered(t.position))
                || existing_frontiers.iter().any(|&o| cov_ex(o))
                || (!forward && covered(base))
            {
                continue;
            }
        }
        let flexible = matches!(cand.priority, Priority::PromptTail | Priority::Ladder);
        accepted.push(PlannedTap {
            position: pos,
            placement: if flexible {
                TapPlacement::Flexible
            } else {
                TapPlacement::Exact
            },
            boundary: cand.shared,
            forward,
        });
    }
    accepted.sort_by_key(|t| t.position);
    accepted
}
