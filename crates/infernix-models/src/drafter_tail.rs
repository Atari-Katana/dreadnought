//! Neural drafter tail heads (`DFlash2`, `DSpark`, `DSpine`) + token probability calibration.

use infernix_core::cuda::DeviceBuffer;
use infernix_ops::adapters::tanh_softcap_f32;
use infernix_ops::elementwise::add_bias_bf16;
use infernix_ops::moe_sampling::argmax_f32;

use crate::drafter_config::DraftBackboneConfig;
use crate::drafter_forward::DraftOutput;
use crate::drafter_kernels::{dl_words, krun};
use crate::drafter_weights::{BlockDrafterWeights, DrafterState, DrafterTailWeights};
use crate::error::ModelResult;
use crate::gpu_exec::GpuExec;

pub(crate) fn softmax_prob_at(scores: &[f32], idx: usize) -> f32 {
    if scores.is_empty() || idx >= scores.len() {
        return 0.0;
    }
    let mx = scores
        .iter()
        .copied()
        .filter(|x| x.is_finite())
        .fold(f32::NEG_INFINITY, f32::max);
    if !mx.is_finite() {
        return 0.0;
    }
    let mut sum = 0.0f64;
    for &x in scores {
        if x.is_finite() {
            sum += f64::from(x - mx).exp();
        }
    }
    if sum <= 0.0 || !scores[idx].is_finite() {
        0.0
    } else {
        (f64::from(scores[idx] - mx).exp() / sum) as f32
    }
}

fn winner_slot(cids: &[i32], winner: i32) -> usize {
    cids.iter().position(|&id| id == winner).unwrap_or(0)
}

fn dl_opt_f32(ret: bool, b: &DeviceBuffer, n: usize) -> ModelResult<Vec<f32>> {
    if ret {
        dl_words(b, n, f32::from_le_bytes)
    } else {
        Ok(Vec::new())
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_tail(
    ex: GpuExec<'_>,
    st: &DrafterState,
    c: &DraftBackboneConfig,
    bw: &BlockDrafterWeights,
    hidden: &DeviceBuffer,
    base_l: &DeviceBuffer,
    rms_d: &DeviceBuffer,
    den_d: &DeviceBuffer,
    packed: &DeviceBuffer,
    msg: &DeviceBuffer,
    anchor: i32,
    k: usize,
    h: usize,
    v: usize,
    ret: bool,
) -> ModelResult<DraftOutput> {
    match &bw.tail {
        DrafterTailWeights::DFlash2 {
            selector_hidden,
            pred_codebook,
            succ_codebook,
        } => {
            if !c.softcap_after_correction && c.softcap > 0.0 {
                let p = base_l.as_device_ptr();
                tanh_softcap_f32(ex.cache, ex.ctx, ex.stream, p, p, k * v, c.softcap)?;
            }
            let (tk, r) = (
                (c.selector_top_k as usize).clamp(1, v),
                c.selector_rank as usize,
            );
            let (cids, tok_d) = (
                DeviceBuffer::alloc(ex.ctx, k * tk * 4)?,
                DeviceBuffer::alloc(ex.ctx, 4)?,
            );
            let (csc, ssc, ph) = (
                ex.alloc_f32(k * tk)?,
                ex.alloc_f32(tk)?,
                ex.alloc_bf16(k * r)?,
            );
            krun!(ex, "topk_f32", k as u32, 256; pl = base_l.as_device_ptr(), pi = cids.as_device_ptr(), pv = csc.as_device_ptr(), ki = k as i32, vi = v as i32, tki = tk as i32);
            ex.stream.synchronize()?;
            let cids_h = dl_words(&cids, k * tk, i32::from_le_bytes)?;
            ex.project(selector_hidden, hidden, k, &ph)?;
            let (mut pred, mut tokens, mut probs, mut edge_scores) = (
                anchor,
                Vec::with_capacity(k),
                Vec::with_capacity(k),
                Vec::new(),
            );
            for i in 0..k {
                krun!(ex, "dflash_selector_step_f32", 1, 256; ppc = pred_codebook.direct_ptr()?, pph = ph.as_device_ptr() + ((i * r * 2) as u64), psc = succ_codebook.direct_ptr()?, pci = cids.as_device_ptr() + ((i * tk * 4) as u64), pcs = csc.as_device_ptr() + ((i * tk * 4) as u64), pos = ssc.as_device_ptr(), pot = tok_d.as_device_ptr(), prd = pred, ri = r as i32, tki = tk as i32, vi = v as i32, cap = c.softcap, acp = i32::from(c.softcap_after_correction));
                ex.stream.synchronize()?;
                pred = dl_words(&tok_d, 1, i32::from_le_bytes)?[0];
                let step_sc = dl_words(&ssc, tk, f32::from_le_bytes)?;
                probs.push(softmax_prob_at(
                    &step_sc,
                    winner_slot(&cids_h[i * tk..(i + 1) * tk], pred),
                ));
                tokens.push(pred);
                if ret {
                    edge_scores.extend(step_sc);
                }
            }
            Ok(DraftOutput {
                probs,
                tokens,
                logits: dl_opt_f32(ret, base_l, k * v)?,
                edge_scores,
            })
        }
        DrafterTailWeights::DSpark {
            markov_emb,
            markov_proj,
            markov_proj_bias,
            fold,
            fold_bias,
            ..
        } => {
            let r = c.markov_rank as usize;
            let (mut s_b, l_b, gi, u_b) = (
                ex.alloc_bf16(r)?,
                ex.alloc_bf16(r)?,
                ex.alloc_bf16(2 * r + 2 * h)?,
                ex.alloc_bf16(3 * r)?,
            );
            let (corr_b, fin_l, tok_d) = (
                ex.alloc_f32(v)?,
                ex.alloc_f32(v)?,
                DeviceBuffer::alloc(ex.ctx, 4)?,
            );
            s_b.memset_zero()?;
            let fr_ptr = st
                .f_ring
                .as_ref()
                .filter(|_| st.ctx_len > 0 && st.ctx_len <= st.max_seq_len)
                .map_or(0u64, |fr| {
                    fr.as_device_ptr() + (((st.ctx_len - 1) * h * 2) as u64)
                });
            let (mut prev, mut tokens, mut probs, mut logits) = (
                anchor,
                Vec::with_capacity(k),
                Vec::with_capacity(k),
                Vec::new(),
            );
            let db = infernix_core::tuning::active_tuning()
                .models
                .drafter_block_threads;
            for i in 0..k {
                krun!(ex, "dspark_gru_in_bf16", (2 * r + 2 * h).div_ceil(db as usize) as u32, db; ps = s_b.as_device_ptr(), pe = markov_emb.direct_ptr()?, pf = hidden.as_device_ptr() + ((i * h * 2) as u64), pfr = fr_ptr, po = gi.as_device_ptr(), ptok = prev, ri = r as i32, hi = h as i32, vi = v as i32);
                ex.project(markov_proj, &gi, 1, &u_b)?;
                let (up, bp) = (u_b.as_device_ptr(), markov_proj_bias.direct_ptr()?);
                add_bias_bf16(ex.cache, ex.ctx, ex.stream, up, bp, up, 1, 3 * r)?;
                krun!(ex, "dspark_gru_state_bf16", r.div_ceil(db as usize) as u32, db; pu = up, ps = s_b.as_device_ptr(), pl = l_b.as_device_ptr(), ri = r as i32);
                ex.project_f32(fold, &l_b, 1, &corr_b)?;
                krun!(ex, "dspark_logits_f32", v.div_ceil(db as usize) as u32, db; pb = base_l.as_device_ptr() + ((i * v * 4) as u64), pc = corr_b.as_device_ptr(), pbi = fold_bias.direct_ptr()?, po = fin_l.as_device_ptr(), vi = v as i32, cap = c.softcap);
                argmax_f32(
                    ex.cache,
                    ex.ctx,
                    ex.stream,
                    fin_l.as_device_ptr(),
                    tok_d.as_device_ptr(),
                    v,
                )?;
                ex.stream.synchronize()?;
                prev = dl_words(&tok_d, 1, i32::from_le_bytes)?[0];
                let row = dl_words(&fin_l, v, f32::from_le_bytes)?;
                probs.push(softmax_prob_at(&row, prev as usize));
                tokens.push(prev);
                if ret {
                    logits.extend(row);
                }
            }
            Ok(DraftOutput {
                probs,
                tokens,
                logits,
                edge_scores: Vec::new(),
            })
        }
        DrafterTailWeights::DSpine {
            gate_bias,
            sender_table,
            tg_table,
            ..
        } => {
            let (tk, br, w) = (
                (c.selector_top_k as usize).clamp(1, v),
                c.bridge_rank.max(1) as usize,
                1 + k,
            );
            let (cids, tok_d, csc, ssc) = (
                DeviceBuffer::alloc(ex.ctx, k * tk * 4)?,
                DeviceBuffer::alloc(ex.ctx, 4)?,
                ex.alloc_f32(k * tk)?,
                ex.alloc_f32(tk)?,
            );
            krun!(ex, "topk_f32", k as u32, 256; pl = base_l.as_device_ptr(), pi = cids.as_device_ptr(), pv = csc.as_device_ptr(), ki = k as i32, vi = v as i32, tki = tk as i32);
            ex.stream.synchronize()?;
            let cids_h = dl_words(&cids, k * tk, i32::from_le_bytes)?;
            let (rms_h, den_h) = (
                dl_words(rms_d, w, f32::from_le_bytes)?,
                dl_words(den_d, w, f32::from_le_bytes)?,
            );
            let (mut sender, mut tokens, mut probs, mut edge_scores) = (
                anchor,
                Vec::with_capacity(k),
                Vec::with_capacity(k),
                Vec::new(),
            );
            for i in 0..k {
                let n = i + 1;
                krun!(ex, "dspine_refine_step_f32", 1, 256; ppr = packed.as_device_ptr() + ((n * 3 * br * 2) as u64), pmr = msg.as_device_ptr() + ((n * br * 2) as u64), pgb = gate_bias.direct_ptr()?, pst = sender_table.direct_ptr()?, ptg = tg_table.as_device_ptr(), pci = cids.as_device_ptr() + ((i * tk * 4) as u64), pcs = csc.as_device_ptr() + ((i * tk * 4) as u64), rm = rms_h[n], dn = den_h[n], pos = ssc.as_device_ptr(), pot = tok_d.as_device_ptr(), snd = sender, ri = br as i32, vi = v as i32, tki = tk as i32);
                ex.stream.synchronize()?;
                sender = dl_words(&tok_d, 1, i32::from_le_bytes)?[0];
                let step_sc = dl_words(&ssc, tk, f32::from_le_bytes)?;
                let dn = den_h[n].max(1e-6);
                let scaled: Vec<f32> = step_sc.iter().map(|&s| s / dn).collect();
                probs.push(softmax_prob_at(
                    &scaled,
                    winner_slot(&cids_h[i * tk..(i + 1) * tk], sender),
                ));
                tokens.push(sender);
                if ret {
                    edge_scores.extend(step_sc);
                }
            }
            Ok(DraftOutput {
                probs,
                tokens,
                logits: dl_opt_f32(ret, base_l, k * v)?,
                edge_scores,
            })
        }
    }
}
