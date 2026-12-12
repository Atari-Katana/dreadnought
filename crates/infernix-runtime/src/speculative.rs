//! Speculative decoding controllers: adaptive draft length calibration (`draft_length.h`),
//! `--spec auto` backend selection, suffix N-gram copy proposer, and greedy / lossless
//! rejection-sampling chain verification.

use std::collections::VecDeque;

use infernix_models::load_options::SpeculativeBackend;
use infernix_models::registry::Architecture;

use crate::error::{RuntimeError, RuntimeResult};
use crate::sampling::{prepare_filtered_probs, splitmix64, uniform_01};
use crate::types::{ReasoningBan, ResolvedSamplingParameters, SpeculativeOptions};

pub const DRAFT_CALIBRATION_BINS: usize = 10;

/// Online decile-binned conditional acceptance EWMA (`runtime/speculative/draft_length.h`).
#[derive(Debug, Clone, PartialEq)]
pub struct DraftCalibration {
    pub accept: [f64; DRAFT_CALIBRATION_BINS],
}

impl Default for DraftCalibration {
    fn default() -> Self {
        let mut s = Self {
            accept: [0.0; DRAFT_CALIBRATION_BINS],
        };
        s.reset();
        s
    }
}

impl DraftCalibration {
    pub fn reset(&mut self) {
        for (i, slot) in self.accept.iter_mut().enumerate() {
            *slot = ((i as f64) + 0.5) / (DRAFT_CALIBRATION_BINS as f64);
        }
    }

    pub fn bin(probability: f32) -> usize {
        ((probability * (DRAFT_CALIBRATION_BINS as f32)) as i32)
            .clamp(0, (DRAFT_CALIBRATION_BINS as i32) - 1) as usize
    }

    pub fn observe(
        &mut self,
        probabilities: &[f32],
        verified: usize,
        accepted: usize,
        weight: f64,
    ) {
        let limit = verified.min(accepted + 1).min(probabilities.len());
        for (j, &p) in probabilities[..limit].iter().enumerate() {
            let slot = &mut self.accept[Self::bin(p)];
            let obs = if j < accepted { 1.0 } else { 0.0 };
            *slot = (1.0 - weight) * *slot + weight * obs;
        }
    }
}

pub fn expected_draft_tokens(cal: &DraftCalibration, probabilities: &[f32], k: usize) -> f64 {
    let mut reach = 1.0;
    let mut tokens = 1.0;
    for &p in probabilities.iter().take(k) {
        reach *= cal.accept[DraftCalibration::bin(p)];
        tokens += reach;
    }
    tokens
}

pub fn calibrated_draft_length(
    cal: &DraftCalibration,
    probabilities: &[f32],
    most: usize,
    per_draft: f64,
    proposal: f64,
    verify: f64,
) -> usize {
    let mut best = 0usize;
    let mut best_score = 1.0 / (1.0 + proposal);
    let mut reach = 1.0;
    let mut tokens = 1.0;
    for (idx, &p) in probabilities.iter().take(most).enumerate() {
        let k = idx + 1;
        reach *= cal.accept[DraftCalibration::bin(p)];
        tokens += reach;
        let score = tokens / (1.0 + proposal + verify + per_draft * (k as f64));
        if score > best_score {
            best_score = score;
            best = k;
        }
    }
    best
}

pub fn pair_draft_width(
    tokens_a: &[f64],
    tokens_b: &[f64],
    least: i32,
    most: i32,
    per_draft: f64,
    proposal: f64,
) -> i32 {
    let cap = most
        .min((tokens_a.len() as i32) - 1)
        .min((tokens_b.len() as i32) - 1);
    let least = least.clamp(0, cap.max(0));
    let mut best = least;
    let mut best_score = -1.0;
    for k in least..=cap {
        let idx = k as usize;
        let score = (tokens_a[idx] + tokens_b[idx]) / (1.0 + proposal + per_draft * f64::from(k));
        if score > best_score {
            best_score = score;
            best = k;
        }
    }
    best
}

/// Resolves `--spec auto` matching the reference selection matrix in `include/infernix/types.h`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct AvailableDrafters {
    pub has_mtp: bool,
    pub has_dflash: bool,
    pub has_dflash2_bundled: bool,
    pub has_dflash2_external: bool,
    pub has_dspark: bool,
    pub has_dspine: bool,
    pub offloaded_experts: bool,
}

impl AvailableDrafters {
    pub fn has_neural_drafter(&self) -> bool {
        self.has_mtp
            || self.has_dflash
            || self.has_dflash2_bundled
            || self.has_dflash2_external
            || self.has_dspark
            || self.has_dspine
    }
}

/// Chooses calibrated neural draft steps bounded by model block/MTP cap and remaining tokens.
pub fn calibrated_neural_steps(cal: &DraftCalibration, max_steps: usize, rem_gen: usize) -> usize {
    let cap = max_steps.min(rem_gen.saturating_sub(1));
    if cap == 0 {
        return 0;
    }
    let ones = vec![1.0f32; cap];
    let rt = &infernix_core::tuning::active_tuning().runtime;
    calibrated_draft_length(
        cal,
        &ones,
        cap,
        rt.spec_cal_per_draft_cost,
        rt.spec_cal_proposal_cost,
        rt.spec_cal_verify_cost,
    )
}

pub fn resolve_speculative_backend(
    arch: Architecture,
    opts: &SpeculativeOptions,
    avail: AvailableDrafters,
) -> (SpeculativeBackend, u32) {
    let backend = if !opts.backend_auto {
        opts.backend
    } else {
        match arch {
            Architecture::Qwen4 => {
                if opts.draft_model.is_some() && avail.has_dflash2_external {
                    SpeculativeBackend::DFlash2
                } else {
                    SpeculativeBackend::None
                }
            }
            Architecture::Inkling2Loop => {
                if opts.draft_model.is_some() && avail.has_dflash2_external {
                    SpeculativeBackend::DFlash2
                } else if avail.has_dspark {
                    SpeculativeBackend::DSpark
                } else if avail.has_dflash2_bundled {
                    SpeculativeBackend::DFlash2
                } else {
                    SpeculativeBackend::None
                }
            }
            Architecture::Qwen3_5 | Architecture::Qwen3_5Moe => {
                if avail.offloaded_experts {
                    if avail.has_mtp {
                        SpeculativeBackend::Mtp
                    } else {
                        SpeculativeBackend::None
                    }
                } else if avail.has_dflash2_bundled {
                    SpeculativeBackend::DFlash2
                } else if avail.has_mtp {
                    SpeculativeBackend::Mtp
                } else if opts.draft_model.is_some() && avail.has_dspine {
                    SpeculativeBackend::DSpine
                } else {
                    SpeculativeBackend::None
                }
            }
        }
    };

    let draft_cap = if opts.draft_tokens != 0 {
        opts.draft_tokens
    } else if opts.draft_tokens_auto {
        match arch {
            Architecture::Qwen4 => 7,
            Architecture::Qwen3_5 | Architecture::Qwen3_5Moe | Architecture::Inkling2Loop => 5,
        }
    } else {
        match backend {
            SpeculativeBackend::None => 0,
            SpeculativeBackend::Mtp => 4,
            _ => 5,
        }
    };
    (backend, draft_cap)
}

/// Real suffix N-gram copy proposer over recent prompt/session tokens (`ngram_min_match 4..=64`).
#[derive(Debug, Clone)]
pub struct NgramProposer {
    pub min_match: usize,
    pub max_draft: usize,
    archive: VecDeque<i32>,
    max_archive: usize,
}

impl NgramProposer {
    pub fn new(min_match: u32, max_draft: u32) -> Self {
        Self {
            min_match: (min_match as usize).clamp(2, 64),
            max_draft: (max_draft as usize).clamp(0, 63),
            archive: VecDeque::new(),
            max_archive: infernix_core::tuning::active_tuning()
                .runtime
                .spec_ngram_max_archive,
        }
    }

    pub fn ingest_history(&mut self, tokens: &[i32]) {
        for &tok in tokens {
            if self.archive.len() >= self.max_archive {
                self.archive.pop_front();
            }
            self.archive.push_back(tok);
        }
    }

    /// Searches `context` (latest session tokens) then archived history for the most recent exact
    /// match of length `>= min_match`, returning up to `max_draft` continuation tokens.
    pub fn propose(&self, context: &[i32], max_tokens: usize) -> Vec<i32> {
        let cap = max_tokens.min(self.max_draft);
        if cap == 0 || context.len() < self.min_match {
            return Vec::new();
        }
        let needle_max = self.min_match.max(8).min(context.len());
        // Try longest suffix down to min_match in context itself first, then session archive.
        for mlen in (self.min_match..=needle_max).rev() {
            let needle = &context[context.len() - mlen..];
            if let Some(found) = rfind_subslice(&context[..context.len() - 1], needle) {
                let start = found + mlen;
                let end = (start + cap).min(context.len() - 1);
                if start < end {
                    return context[start..end].to_vec();
                }
            }
            if self.archive.len() > mlen {
                let (a, b) = self.archive.as_slices();
                let arch: Vec<i32> = if b.is_empty() {
                    a.to_vec()
                } else {
                    [a, b].concat()
                };
                if let Some(found) = rfind_subslice(&arch[..arch.len() - 1], needle) {
                    let start = found + mlen;
                    let end = (start + cap).min(arch.len());
                    if start < end {
                        return arch[start..end].to_vec();
                    }
                }
            }
        }
        Vec::new()
    }
}

fn rfind_subslice(haystack: &[i32], needle: &[i32]) -> Option<usize> {
    if needle.is_empty() || haystack.len() < needle.len() {
        return None;
    }
    haystack.windows(needle.len()).rposition(|w| w == needle)
}

#[derive(Debug, Clone, PartialEq)]
pub struct VerifyDecision {
    pub accepted_tokens: Vec<(i32, f32)>,
    pub drafts_accepted: usize,
    pub total_emitted: usize,
}

/// Verifies `draft_tokens[..K]` against `target_logits[K+1][vocab]`:
/// - Greedy (`temperature <= 0`): exact prefix equality with `argmax`, then correction/bonus token.
/// - Sampled: exact lossless speculative rejection sampling (with uniform target law check against
///   draft proposal probs, or 1.0 for one-hot copy drafts), then residual/bonus sample!
#[allow(clippy::too_many_arguments)]
pub fn verify_draft_chain(
    target_logits: &[f32],
    vocab_size: usize,
    draft_tokens: &[i32],
    draft_probs: Option<&[f32]>,
    params: &ResolvedSamplingParameters,
    history: &[i32],
    seed_base: u64,
    mask_words: Option<&[u32]>,
    ban: Option<ReasoningBan>,
) -> RuntimeResult<VerifyDecision> {
    let k = draft_tokens.len();
    if target_logits.len() < (k + 1) * vocab_size {
        return Err(RuntimeError::SpeculativeMismatch(format!(
            "target_logits len {} < expected {}",
            target_logits.len(),
            (k + 1) * vocab_size
        )));
    }
    let mut local_hist = history.to_vec();
    let mut accepted_tokens = Vec::with_capacity(k + 1);
    let mut drafts_accepted = 0usize;

    for i in 0..k {
        let row = &target_logits[i * vocab_size..(i + 1) * vocab_size];
        let probs = prepare_filtered_probs(row, params, &local_hist, mask_words, ban);
        if probs.is_empty() {
            return Err(RuntimeError::InvalidOptions(
                "all tokens masked during speculative verification".into(),
            ));
        }
        let max_l = row
            .iter()
            .map(|&v| f64::from(v))
            .fold(f64::NEG_INFINITY, f64::max);
        let lse = max_l
            + row
                .iter()
                .map(|&v| (f64::from(v) - max_l).exp())
                .sum::<f64>()
                .ln();

        let draft_id = draft_tokens[i];
        if params.temperature <= 0.0 {
            let best = probs
                .iter()
                .max_by(|a, b| {
                    a.1.partial_cmp(&b.1)
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then_with(|| b.0.cmp(&a.0))
                })
                .unwrap();
            let lp = (f64::from(best.1) - lse) as f32;
            accepted_tokens.push((best.0, lp));
            if best.0 != draft_id {
                return Ok(VerifyDecision {
                    accepted_tokens,
                    drafts_accepted,
                    total_emitted: i + 1,
                });
            }
            drafts_accepted += 1;
            local_hist.push(best.0);
        } else {
            let p_t = probs
                .iter()
                .find(|&&(id, _, _)| id == draft_id)
                .map_or(0.0, |&(_, _, p)| p);
            let q_d = draft_probs
                .and_then(|qp| qp.get(i))
                .copied()
                .map_or(1.0, |q| f64::from(q).max(1e-12));
            let u = uniform_01(splitmix64(seed_base ^ (i as u64)));
            if u < (p_t / q_d).min(1.0) {
                let raw_l = row.get(draft_id as usize).copied().unwrap_or(0.0);
                accepted_tokens.push((draft_id, (f64::from(raw_l) - lse) as f32));
                drafts_accepted += 1;
                local_hist.push(draft_id);
            } else {
                // Draw correction token from normalized residual target law (exact distribution parity).
                let mut rem = Vec::with_capacity(probs.len());
                let mut rsum = 0.0;
                for &(tid, rl, pt) in &probs {
                    let qv = if tid == draft_id { q_d } else { 0.0 };
                    let diff = (pt - qv).max(0.0);
                    rsum += diff;
                    rem.push((tid, rl, diff));
                }
                let pick_u = uniform_01(splitmix64(seed_base ^ 0x9E37_79B9_u64 ^ (i as u64)));
                let mut acc = 0.0;
                let mut chosen = rem
                    .iter()
                    .rfind(|&&(_, _, d)| d > 0.0)
                    .map_or((probs[0].0, probs[0].1), |&(tid, rl, _)| (tid, rl));
                if rsum > 0.0 {
                    for &(tid, rl, d) in &rem {
                        if d <= 0.0 {
                            continue;
                        }
                        acc += d / rsum;
                        if pick_u <= acc {
                            chosen = (tid, rl);
                            break;
                        }
                    }
                }
                accepted_tokens.push((chosen.0, (f64::from(chosen.1) - lse) as f32));
                return Ok(VerifyDecision {
                    accepted_tokens,
                    drafts_accepted,
                    total_emitted: i + 1,
                });
            }
        }
    }

    // All K drafts accepted: sample bonus token from row K.
    let last_row = &target_logits[k * vocab_size..(k + 1) * vocab_size];
    let bonus = crate::sampling::sample_next_token(
        last_row,
        params,
        &local_hist,
        mask_words,
        ban,
        seed_base ^ (k as u64),
    )?;
    accepted_tokens.push(bonus);
    Ok(VerifyDecision {
        accepted_tokens,
        drafts_accepted,
        total_emitted: k + 1,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auto_selection_and_residual_fallback() {
        let opts = SpeculativeOptions {
            backend_auto: true,
            ..Default::default()
        };
        let q4 = AvailableDrafters {
            has_mtp: true,
            ..Default::default()
        };
        let q35 = AvailableDrafters {
            has_dflash: true,
            ..Default::default()
        };
        assert_eq!(
            resolve_speculative_backend(Architecture::Qwen4, &opts, q4).0,
            SpeculativeBackend::None
        );
        assert_eq!(
            resolve_speculative_backend(Architecture::Qwen3_5, &opts, q35).0,
            SpeculativeBackend::None
        );

        let logits = [0.0f32, -30.0, 2.0, -30.0, 0.0, 0.0, 0.0, 0.0];
        let params = ResolvedSamplingParameters {
            temperature: 1.0,
            ..Default::default()
        };
        let mut saw_reject = false;
        for seed in 0..32u64 {
            let dec = verify_draft_chain(
                &logits,
                4,
                &[0],
                Some(&[1.0]),
                &params,
                &[],
                seed,
                None,
                None,
            )
            .unwrap();
            if dec.drafts_accepted == 0 {
                saw_reject = true;
                assert_eq!(dec.accepted_tokens[0].0, 2);
            }
        }
        assert!(saw_reject);
    }
}
