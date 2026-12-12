//! Sampling parameter resolution, validation, penalty application, bitmask/ban filtering,
//! greedy argmax, and deterministic Gumbel-max / SplitMix64 sampling (`runtime/contract/sampling.cpp`).

use std::collections::HashMap;

use half::bf16;

use crate::error::{RuntimeError, RuntimeResult};
use crate::types::{
    GenerationRequest, LogitsDtype, ModelSamplingDefaults, ReasoningBan,
    ResolvedSamplingParameters, SamplingMode, SamplingOverrides,
};

/// Returns `true` when `req` can be sampled directly on GPU with 8B async D2H.
pub fn can_gpu_sample(req: &GenerationRequest) -> bool {
    req.compiled_grammar.is_none()
        && req.sampling.presence_penalty == 0.0
        && req.sampling.frequency_penalty == 0.0
        && req.sampling.logits_dtype == LogitsDtype::Fp32
        && !req.reasoning_ban.active()
        && (req.sampling.temperature <= 0.0 || req.sampling.top_k == 1 || req.sampling.gumbel_max)
}

/// Resolves preset + overrides + constrained-output rules matching `runtime/contract/sampling.cpp`.
pub fn resolve_sampling(
    defaults: ModelSamplingDefaults,
    mode: SamplingMode,
    overrides: SamplingOverrides,
    constrained_output: bool,
    gumbel_max: bool,
    logits_dtype: LogitsDtype,
) -> RuntimeResult<ResolvedSamplingParameters> {
    let mut preset = defaults.for_mode(mode);
    if constrained_output {
        preset.presence_penalty = 0.0;
        preset.frequency_penalty = 0.0;
    }
    let mut resolved = ResolvedSamplingParameters {
        temperature: overrides.temperature.unwrap_or(preset.temperature),
        top_k: overrides.top_k.unwrap_or(preset.top_k),
        top_p: overrides.top_p.unwrap_or(preset.top_p),
        min_p: overrides.min_p.unwrap_or(preset.min_p),
        presence_penalty: overrides
            .presence_penalty
            .unwrap_or(preset.presence_penalty),
        frequency_penalty: overrides
            .frequency_penalty
            .unwrap_or(preset.frequency_penalty),
        seed: overrides.seed.unwrap_or(0),
        gumbel_max,
        logits_dtype,
    };
    let rt = &infernix_core::tuning::active_tuning().runtime;
    if resolved.top_k == 0 && !defaults.full_vocabulary {
        resolved.top_k = rt.sampling_default_top_k;
    }
    validate_sampling(
        &resolved,
        defaults.full_vocabulary,
        rt.sampling_max_top_k_bound,
    )?;
    Ok(resolved)
}

fn validate_sampling(
    s: &ResolvedSamplingParameters,
    full_vocab: bool,
    max_top_k_bound: i32,
) -> RuntimeResult<()> {
    if !s.temperature.is_finite()
        || !s.top_p.is_finite()
        || !s.min_p.is_finite()
        || !s.presence_penalty.is_finite()
        || !s.frequency_penalty.is_finite()
    {
        return Err(RuntimeError::InvalidOptions(
            "sampling parameters must be finite".into(),
        ));
    }
    if !(0.0..=2.0).contains(&s.temperature) {
        return Err(RuntimeError::InvalidOptions(
            "temperature must be in [0, 2]".into(),
        ));
    }
    let min_k = if full_vocab { 0 } else { 1 };
    if s.top_k < min_k || s.top_k > max_top_k_bound {
        return Err(RuntimeError::InvalidOptions(format!(
            "resolved top_k {} must be in [{min_k}, {max_top_k_bound}]",
            s.top_k
        )));
    }
    if !(0.0..=1.0).contains(&s.top_p) {
        return Err(RuntimeError::InvalidOptions(
            "top_p must be in [0, 1]".into(),
        ));
    }
    if !(0.0..=1.0).contains(&s.min_p) {
        return Err(RuntimeError::InvalidOptions(
            "min_p must be in [0, 1]".into(),
        ));
    }
    if !(-2.0..=2.0).contains(&s.presence_penalty) || !(-2.0..=2.0).contains(&s.frequency_penalty) {
        return Err(RuntimeError::InvalidOptions(
            "presence_penalty and frequency_penalty must be in [-2, 2]".into(),
        ));
    }
    Ok(())
}

/// Computes `log_softmax` probabilities in FP64 from raw FP32 logits (for causal scoring & logprobs).
pub fn log_softmax_row(logits: &[f32]) -> Vec<f64> {
    if logits.is_empty() {
        return Vec::new();
    }
    let max_l = logits
        .iter()
        .map(|&v| f64::from(v))
        .fold(f64::NEG_INFINITY, f64::max);
    let sum_exp: f64 = logits.iter().map(|&v| (f64::from(v) - max_l).exp()).sum();
    let lse = max_l + sum_exp.ln();
    logits.iter().map(|&v| f64::from(v) - lse).collect()
}

/// Applies penalties, BF16 rounding (if enabled), grammar bitmask, and [`ReasoningBan`], then
/// returns normalized target probabilities over allowed tokens (or empty if all masked).
pub fn prepare_filtered_probs(
    logits: &[f32],
    params: &ResolvedSamplingParameters,
    history: &[i32],
    mask_words: Option<&[u32]>,
    ban: Option<ReasoningBan>,
) -> Vec<(i32, f32, f64)> {
    let mut counts: HashMap<i32, u32> = HashMap::new();
    if params.presence_penalty != 0.0 || params.frequency_penalty != 0.0 {
        for &tok in history {
            *counts.entry(tok).or_insert(0) += 1;
        }
    }

    let mut adjusted: Vec<(i32, f32)> = Vec::with_capacity(logits.len());
    for (idx, &raw) in logits.iter().enumerate() {
        let tid = idx as i32;
        if let Some(words) = mask_words {
            let w = words.get(idx >> 5).copied().unwrap_or(0);
            if ((w >> (idx & 31)) & 1) == 0 {
                continue;
            }
        }
        if let Some(b) = ban
            && b.active()
            && (tid == b.withheld || tid == b.ends[0] || tid == b.ends[1])
        {
            continue;
        }
        let mut l = match params.logits_dtype {
            LogitsDtype::Fp32 => raw,
            LogitsDtype::Bf16 => bf16::from_f32(raw).to_f32(),
        };
        if let Some(&cnt) = counts.get(&tid)
            && cnt > 0
        {
            l -= params.presence_penalty;
            l -= params.frequency_penalty * (cnt as f32);
        }
        if l.is_finite() {
            adjusted.push((tid, l));
        }
    }
    if adjusted.is_empty() {
        return Vec::new();
    }

    if params.temperature <= 0.0 {
        return adjusted
            .into_iter()
            .map(|(id, l)| (id, l, f64::from(l)))
            .collect();
    }

    let inv_temp = 1.0f64 / f64::from(params.temperature);
    let cmp_desc = |a: &(i32, f32), b: &(i32, f32)| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    };
    if params.top_k > 0 && (params.top_k as usize) < adjusted.len() {
        let k = params.top_k as usize;
        adjusted.select_nth_unstable_by(k - 1, cmp_desc);
        adjusted.truncate(k);
    }
    adjusted.sort_unstable_by(cmp_desc);

    let max_scaled = f64::from(adjusted[0].1) * inv_temp;
    let mut probs: Vec<(i32, f32, f64)> = adjusted
        .iter()
        .map(|&(id, l)| (id, l, (f64::from(l) * inv_temp - max_scaled).exp()))
        .collect();
    let total: f64 = probs.iter().map(|p| p.2).sum();
    if total <= 0.0 {
        return Vec::new();
    }
    for p in &mut probs {
        p.2 /= total;
    }

    if params.min_p > 0.0 {
        let thresh = probs[0].2 * f64::from(params.min_p);
        probs.retain(|p| p.2 >= thresh);
    }
    if params.top_p < 1.0 && probs.len() > 1 {
        let mut cum = 0.0;
        let mut keep = 0usize;
        for p in &probs {
            cum += p.2;
            keep += 1;
            if cum >= f64::from(params.top_p) {
                break;
            }
        }
        probs.truncate(keep.max(1));
    }

    let norm: f64 = probs.iter().map(|p| p.2).sum();
    if norm > 0.0 {
        for p in &mut probs {
            p.2 /= norm;
        }
    }
    probs
}

/// Samples one token ID and its unconditional log-probability from `logits[vocab]`.
pub fn sample_next_token(
    logits: &[f32],
    params: &ResolvedSamplingParameters,
    history: &[i32],
    mask_words: Option<&[u32]>,
    ban: Option<ReasoningBan>,
    step_seed: u64,
) -> RuntimeResult<(i32, f32)> {
    if params.temperature <= 0.0
        && params.presence_penalty == 0.0
        && params.frequency_penalty == 0.0
        && mask_words.is_none()
        && ban.is_none_or(|b| !b.active())
    {
        let mut best_id = -1i32;
        let mut best_adj = f32::NEG_INFINITY;
        let mut full_max = f64::NEG_INFINITY;
        for (idx, &raw) in logits.iter().enumerate() {
            let rf = f64::from(raw);
            if rf > full_max {
                full_max = rf;
            }
            let l = match params.logits_dtype {
                LogitsDtype::Fp32 => raw,
                LogitsDtype::Bf16 => bf16::from_f32(raw).to_f32(),
            };
            if l.is_finite()
                && (best_id < 0 || l > best_adj || (l == best_adj && (idx as i32) < best_id))
            {
                best_id = idx as i32;
                best_adj = l;
            }
        }
        if best_id < 0 {
            return Err(RuntimeError::InvalidOptions(
                "all vocabulary tokens were masked or non-finite during sampling".into(),
            ));
        }
        let sum_exp: f64 = logits
            .iter()
            .map(|&v| (f64::from(v) - full_max).exp())
            .sum();
        let lse = full_max + sum_exp.ln();
        let lp = (f64::from(best_adj) - lse) as f32;
        return Ok((best_id, lp));
    }
    let candidates = prepare_filtered_probs(logits, params, history, mask_words, ban);
    if candidates.is_empty() {
        return Err(RuntimeError::InvalidOptions(
            "all vocabulary tokens were masked or non-finite during sampling".into(),
        ));
    }
    let full_max = logits
        .iter()
        .map(|&v| f64::from(v))
        .fold(f64::NEG_INFINITY, f64::max);
    let lse = full_max
        + logits
            .iter()
            .map(|&v| (f64::from(v) - full_max).exp())
            .sum::<f64>()
            .ln();

    if params.temperature <= 0.0 || candidates.len() == 1 {
        let best = candidates
            .iter()
            .max_by(|a, b| {
                a.1.partial_cmp(&b.1)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| b.0.cmp(&a.0))
            })
            .unwrap();
        let lp = (f64::from(best.1) - lse) as f32;
        return Ok((best.0, lp));
    }

    let picked = if params.gumbel_max {
        let mut best_id = candidates[0].0;
        let mut best_log = candidates[0].1;
        let mut best_score = f64::NEG_INFINITY;
        for &(tid, raw_l, p) in &candidates {
            let u = uniform_01(splitmix64(step_seed ^ (tid as u64))).clamp(1e-12, 1.0 - 1e-12);
            let gumbel = -(-u.ln()).ln();
            let score = p.ln() + gumbel;
            if score > best_score {
                best_score = score;
                best_id = tid;
                best_log = raw_l;
            }
        }
        (best_id, best_log)
    } else {
        let u = uniform_01(splitmix64(step_seed));
        let mut acc = 0.0;
        let mut chosen = (candidates[0].0, candidates[0].1);
        for &(tid, raw_l, p) in &candidates {
            acc += p;
            if u <= acc {
                chosen = (tid, raw_l);
                break;
            }
        }
        chosen
    };
    let lp = (f64::from(picked.1) - lse) as f32;
    Ok((picked.0, lp))
}

pub fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

pub fn uniform_01(hash_word: u64) -> f64 {
    ((hash_word >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}
