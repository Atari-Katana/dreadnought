//! Top-level neural drafter forward execution (`MTP` + dispatch to `drafter_block`).

use infernix_core::cuda::{CudaContext, CudaStream, DeviceBuffer};
use infernix_ops::elementwise::embed_gather_bf16;
use infernix_ops::moe_sampling::argmax_f32;
use infernix_ops::norm_rope::RmsEpilogue;

use crate::drafter_block::{ingest_block_context, propose_block};
use crate::drafter_kernels::{dl_words, run_gated_attn};
use crate::drafter_tail::softmax_prob_at;
use crate::drafter_weights::{DrafterModel, DrafterState, DrafterWeights, MtpWeights};
use crate::error::{ModelError, ModelResult};
use crate::gpu_exec::GpuExec;
use crate::kv_state::PagedKvLayer;
use crate::moe_dispatch::{MoeDispatchOptions, SharedMoeBranch, run_sparse_moe, run_swiglu_mlp};
use crate::qwen3_5_config::FfnConfig;
use crate::qwen3_5_weights::FfnWeights;
use crate::weights_loader::DeviceWeight;

pub struct DraftOutput {
    pub tokens: Vec<i32>,
    pub probs: Vec<f32>,
    pub logits: Vec<f32>,
    pub edge_scores: Vec<f32>,
}

fn rms_o(
    ex: GpuExec<'_>,
    x: &DeviceBuffer,
    w: &DeviceWeight,
    o: &DeviceBuffer,
    t: usize,
    h: usize,
    eps: f32,
) -> ModelResult<()> {
    ex.rmsnorm(x, w.direct_ptr()?, o, t, h, eps, RmsEpilogue::Offset)
}

#[allow(clippy::too_many_arguments)]
fn run_mtp_block(
    ex: GpuExec<'_>,
    m: &DrafterModel,
    mw: &MtpWeights,
    kv: &mut PagedKvLayer,
    toks: &[i32],
    prev_h: &DeviceBuffer,
    past: usize,
    temb: &DeviceWeight,
) -> ModelResult<DeviceBuffer> {
    let (t, h, tm) = (
        toks.len(),
        m.target_meta.hidden_size as usize,
        &m.target_meta,
    );
    let (e, x, norm, out, cat) = (
        ex.alloc_bf16(t * h)?,
        ex.alloc_bf16(t * h)?,
        ex.alloc_bf16(t * h)?,
        ex.alloc_bf16(t * h)?,
        ex.alloc_bf16(t * 2 * h)?,
    );
    let td = ex.upload_i32(toks)?;
    embed_gather_bf16(
        ex.cache,
        ex.ctx,
        ex.stream,
        temb.direct_ptr()?,
        td.as_device_ptr(),
        e.as_device_ptr(),
        t,
        h,
        tm.vocab_size as usize,
    )?;
    rms_o(ex, &e, &mw.embedding_norm, &e, t, h, tm.rms_norm_eps)?;
    rms_o(ex, prev_h, &mw.hidden_norm, &norm, t, h, tm.rms_norm_eps)?;
    ex.scatter_2d(&e, &cat, t, h, 2 * h, 0)?;
    ex.scatter_2d(&norm, &cat, t, h, 2 * h, h)?;
    ex.project(&mw.input_projection, &cat, t, &x)?;
    rms_o(ex, &x, &mw.block_input_norm, &norm, t, h, tm.rms_norm_eps)?;
    let pos = ex.upload_i32(&(past as i32..(past + t) as i32).collect::<Vec<_>>())?;
    let aw = &mw.attention;
    let w = [
        &aw.query,
        &aw.key,
        &aw.gate,
        &aw.value,
        &aw.query_norm,
        &aw.key_norm,
        &aw.output,
    ];
    run_gated_attn(
        ex,
        w,
        kv,
        &norm,
        &pos,
        None,
        past,
        t,
        tm.attention.unwrap(),
        tm.rotary_dim as usize,
        tm.rope_theta,
        tm.mrope_section,
        tm.rms_norm_eps,
        &out,
    )?;
    ex.residual_add(&x, &out, &x, t * h)?;
    rms_o(
        ex,
        &x,
        &mw.block_post_attention_norm,
        &norm,
        t,
        h,
        tm.rms_norm_eps,
    )?;
    match (&mw.ffn, tm.ffn.unwrap()) {
        (FfnWeights::Dense(mlp), FfnConfig::Dense(dc)) => run_swiglu_mlp(
            ex.cache,
            ex.ctx,
            ex.stream,
            norm.as_device_ptr(),
            mlp,
            t,
            dc.intermediate_size as usize,
            0.0,
            0.0,
            out.as_device_ptr(),
        )?,
        (FfnWeights::Moe(moe), FfnConfig::Moe(mc)) => {
            let sh = SharedMoeBranch {
                mlp: moe.shared.mlp.clone(),
                score_gate: Some(moe.shared_score.clone()),
            };
            let opt = MoeDispatchOptions {
                num_experts: mc.num_experts as usize,
                top_k: mc.num_experts_per_tok as usize,
                hidden_size: h,
                intermediate_size: mc.moe_intermediate_size as usize,
                use_sigmoid: false,
                renorm: true,
                route_scale: 1.0,
                gate_softcap: 0.0,
                up_softcap: 0.0,
            };
            run_sparse_moe(
                ex.cache,
                ex.ctx,
                ex.stream,
                norm.as_device_ptr(),
                &moe.router,
                None,
                &moe.experts,
                Some(&sh),
                opt,
                t,
                out.as_device_ptr(),
            )?;
        }
        _ => unreachable!(),
    }
    ex.residual_add(&x, &out, &x, t * h)?;
    rms_o(ex, &x, &mw.final_norm, &norm, t, h, tm.rms_norm_eps)?;
    Ok(norm)
}

impl DrafterModel {
    #[allow(clippy::too_many_arguments)]
    pub fn ingest_context(
        &self,
        ctx: &CudaContext,
        stream: &CudaStream,
        st: &mut DrafterState,
        tokens: &[i32],
        taps: Option<&DeviceBuffer>,
        last_h: &DeviceBuffer,
        temb: &DeviceWeight,
    ) -> ModelResult<()> {
        let t = tokens.len();
        if t == 0 {
            return Ok(());
        }
        let ex = GpuExec {
            cache: &self.cache,
            ctx,
            stream,
        };
        let h = self.target_meta.hidden_size as usize;
        match &self.weights {
            DrafterWeights::Mtp(mw) => {
                let (m, h_in, tok_in) = if let Some(prev) = &st.last_target_hidden {
                    let b = ex.alloc_bf16(t * h)?;
                    ex.scatter_2d(prev, &b, 1, h, t * h, 0)?;
                    if t > 1 {
                        let sl = ex.alloc_bf16((t - 1) * h)?;
                        ex.slice_2d(last_h, &sl, 1, t * h, (t - 1) * h, 0)?;
                        ex.scatter_2d(&sl, &b, 1, (t - 1) * h, t * h, h)?;
                    }
                    (t, b, tokens.to_vec())
                } else if t > 1 {
                    let sl = ex.alloc_bf16((t - 1) * h)?;
                    ex.slice_2d(last_h, &sl, 1, t * h, (t - 1) * h, 0)?;
                    (t - 1, sl, tokens[1..].to_vec())
                } else {
                    (0, ex.alloc_bf16(1)?, Vec::new())
                };
                if m > 0 {
                    let cap = st.max_seq_len.min(st.kv_layers[0].max_pages * 64);
                    if st.ctx_len + m > cap {
                        return Err(ModelError::InvalidInput(
                            "MTP context capacity exceeded".into(),
                        ));
                    }
                    let _ = run_mtp_block(
                        ex,
                        self,
                        mw,
                        &mut st.kv_layers[0],
                        &tok_in,
                        &h_in,
                        st.ctx_len,
                        temb,
                    )?;
                    st.ctx_len += m;
                }
                let lh = ex.alloc_bf16(h)?;
                ex.slice_2d(last_h, &lh, 1, t * h, h, (t - 1) * h)?;
                stream.synchronize()?;
                st.last_target_hidden = Some(lh);
                Ok(())
            }
            DrafterWeights::Block(c, bw) => {
                let taps = taps
                    .ok_or_else(|| ModelError::InvalidInput("block drafter needs taps".into()))?;
                ingest_block_context(self, ex, c, bw, st, taps, t)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn propose(
        &self,
        ctx: &CudaContext,
        stream: &CudaStream,
        st: &mut DrafterState,
        anchor: i32,
        steps: usize,
        temb: &DeviceWeight,
        thead: &DeviceWeight,
        ret_logits: bool,
    ) -> ModelResult<DraftOutput> {
        let ex = GpuExec {
            cache: &self.cache,
            ctx,
            stream,
        };
        let v = self.target_meta.vocab_size as usize;
        if steps == 0 {
            return Ok(DraftOutput {
                tokens: Vec::new(),
                probs: Vec::new(),
                logits: Vec::new(),
                edge_scores: Vec::new(),
            });
        }
        if anchor < 0 || (anchor as usize) >= v {
            return Err(ModelError::InvalidInput(format!(
                "anchor token {anchor} out of vocab range [0, {v})"
            )));
        }
        match &self.weights {
            DrafterWeights::Mtp(mw) => {
                let cap = st.max_seq_len.min(st.kv_layers[0].max_pages * 64);
                if st.ctx_len + steps > cap {
                    return Err(ModelError::InvalidInput(
                        "MTP propose capacity exceeded".into(),
                    ));
                }
                let cur_h = st
                    .last_target_hidden
                    .as_ref()
                    .ok_or_else(|| ModelError::InvalidInput("MTP missing target hidden".into()))?;
                let (mut tmp_h, mut cur_tok, mut tokens, mut probs, mut logits) = (
                    None,
                    anchor,
                    Vec::with_capacity(steps),
                    Vec::with_capacity(steps),
                    Vec::new(),
                );
                let (log_d, tok_d) = (ex.alloc_f32(v)?, DeviceBuffer::alloc(ctx, 4)?);
                for i in 0..steps {
                    let h_in = tmp_h.as_ref().unwrap_or(cur_h);
                    tmp_h = Some(run_mtp_block(
                        ex,
                        self,
                        mw,
                        &mut st.kv_layers[0],
                        &[cur_tok],
                        h_in,
                        st.ctx_len + i,
                        temb,
                    )?);
                    ex.project_f32(thead, tmp_h.as_ref().unwrap(), 1, &log_d)?;
                    argmax_f32(
                        ex.cache,
                        ctx,
                        stream,
                        log_d.as_device_ptr(),
                        tok_d.as_device_ptr(),
                        v,
                    )?;
                    stream.synchronize()?;
                    cur_tok = dl_words(&tok_d, 1, i32::from_le_bytes)?[0];
                    let row = dl_words(&log_d, v, f32::from_le_bytes)?;
                    probs.push(softmax_prob_at(&row, cur_tok as usize));
                    tokens.push(cur_tok);
                    if ret_logits {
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
            DrafterWeights::Block(c, bw) => {
                propose_block(self, ex, st, c, bw, anchor, steps, temb, thead, ret_logits)
            }
        }
    }
}
