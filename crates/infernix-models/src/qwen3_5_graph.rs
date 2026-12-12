//! Steady-state `T=1` decode CUDA Graph cache, layer body execution, and final logit projection
//! for `Qwen3_5Model`.

use infernix_core::cuda::{CUdeviceptr, CudaContext, CudaGraph, CudaGraphExec, CudaStream};
use infernix_core::tuning::tuning_epoch;
use infernix_ops::adapters::direction_cut_bf16;
use infernix_ops::norm_rope::{RmsEpilogue, rmsnorm_bf16};

use crate::attn_layer::run_qwen3_5_attention_into;
use crate::error::ModelResult;
use crate::forward_scratch::ForwardScratch;
use crate::gdn_layer::{GdnRunDims, run_gdn_layer_into};
use crate::gpu_exec::GpuExec;
use crate::kv_state::PagedKvLayer;
use crate::mlp_dispatch::{can_gdn_ab_packed, fused_gate_up_geom};
use crate::moe_dispatch::{
    MoeDispatchOptions, SharedMoeBranch, run_sparse_moe, run_swiglu_mlp_fused,
};
use crate::qwen3_5_config::{FfnConfig, TextConfig};
use crate::qwen3_5_forward::Qwen3_5Model;
use crate::qwen3_5_weights::{FfnWeights, MixerWeights, Qwen3_5State, Qwen3_5Weights};
use crate::weight_placement::gather_embeddings_bf16_async;
use crate::weights_loader::{DeviceWeight, DeviceWeightBacking};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodeGraphKey {
    pub num_splits: usize,
    pub apply_ablate: bool,
    pub alloc_epoch: u64,
    pub tuning_epoch: u64,
}

pub struct DecodeGraphCache {
    pub key: DecodeGraphKey,
    pub exec: CudaGraphExec,
}

/// Per-sequence decode CUDA Graph warm/captured cache owned by [`Qwen3_5State`].
#[derive(Default)]
pub struct DecodeGraphState {
    pub disabled: bool,
    pub warm_key: Option<DecodeGraphKey>,
    pub cached: Option<DecodeGraphCache>,
}

fn is_direct_no_lora(w: &DeviceWeight) -> bool {
    w.lora.is_none() && matches!(w.backing, DeviceWeightBacking::Direct { .. })
}

/// Returns `true` when `Qwen3_5Model` weights and runtime env support `T=1` CUDA Graph capture.
pub fn can_use_decode_graph(cfg: &TextConfig, weights: &Qwen3_5Weights) -> bool {
    if std::env::var_os("INFERNIX_DISABLE_CUDA_GRAPH")
        .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
    {
        return false;
    }
    let FfnConfig::Dense(dc) = cfg.ffn else {
        return false;
    };
    let inter = dc.intermediate_size as usize;
    if !is_direct_no_lora(&weights.final_norm) || !is_direct_no_lora(&weights.output_head) {
        return false;
    }
    for layer in &weights.layers {
        if !is_direct_no_lora(&layer.input_norm) || !is_direct_no_lora(&layer.post_attention_norm) {
            return false;
        }
        match &layer.mixer {
            MixerWeights::Attention(a) => {
                if !is_direct_no_lora(&a.query)
                    || !is_direct_no_lora(&a.key)
                    || !is_direct_no_lora(&a.gate)
                    || !is_direct_no_lora(&a.value)
                    || !is_direct_no_lora(&a.query_norm)
                    || !is_direct_no_lora(&a.key_norm)
                    || !is_direct_no_lora(&a.output)
                {
                    return false;
                }
            }
            MixerWeights::Gdn(g) => {
                let vh = cfg.gdn.map_or(0, |gc| gc.linear_num_value_heads as usize);
                let ab_ok = can_gdn_ab_packed(&g.a_projection, &g.b_projection, vh).is_some()
                    || (is_direct_no_lora(&g.a_projection) && is_direct_no_lora(&g.b_projection));
                if !is_direct_no_lora(&g.query)
                    || !is_direct_no_lora(&g.key)
                    || !is_direct_no_lora(&g.value)
                    || !is_direct_no_lora(&g.z)
                    || !ab_ok
                    || !is_direct_no_lora(&g.a_log)
                    || !is_direct_no_lora(&g.dt_bias)
                    || !is_direct_no_lora(&g.convolution)
                    || !is_direct_no_lora(&g.norm)
                    || !is_direct_no_lora(&g.output)
                {
                    return false;
                }
            }
        }
        let FfnWeights::Dense(mlp) = &layer.ffn else {
            return false;
        };
        let gu_ok = fused_gate_up_geom(&mlp.gate, &mlp.up, inter).is_some()
            || (is_direct_no_lora(&mlp.gate) && is_direct_no_lora(&mlp.up));
        if !gu_ok || !is_direct_no_lora(&mlp.down) {
            return false;
        }
    }
    true
}

/// Ensures Split-K scratch buffers and builds `DecodeGraphKey` for `(past_len, apply_ablate)`.
pub fn prepare_decode_graph_key(
    ctx: &CudaContext,
    cfg: &TextConfig,
    state: &mut Qwen3_5State,
    apply_ablate: bool,
) -> ModelResult<(usize, DecodeGraphKey)> {
    let end = state.past_len + 1;
    let num_splits = PagedKvLayer::choose_splitk_splits(1, end);
    if num_splits > 1
        && let Some(attn) = cfg.attention
    {
        let nh = attn.num_attention_heads as usize;
        for kv in &mut state.kv_layers {
            let _ = kv.ensure_splitk_scratch(ctx, 1, nh, num_splits)?;
        }
    }
    let key = DecodeGraphKey {
        num_splits,
        apply_ablate,
        alloc_epoch: state.scratch.alloc_epoch,
        tuning_epoch: tuning_epoch(),
    };
    Ok((num_splits, key))
}

/// Runs warm pass, captures `CudaGraph`, or replays cached `CudaGraphExec` for a `T=1` step.
pub fn execute_or_capture_t1_graph<F>(
    stream: &CudaStream,
    dg: &mut DecodeGraphState,
    key: DecodeGraphKey,
    mut body: F,
) -> ModelResult<()>
where
    F: FnMut(&CudaStream) -> ModelResult<u64>,
{
    if let Some(ref c) = dg.cached
        && c.key == key
    {
        c.exec.launch(stream)?;
        return Ok(());
    }
    if dg.warm_key != Some(key) {
        let post_epoch = body(stream)?;
        dg.warm_key = Some(DecodeGraphKey {
            alloc_epoch: post_epoch,
            ..key
        });
        return Ok(());
    }
    let mut err_slot: Option<crate::error::ModelError> = None;
    let graph = CudaGraph::capture(stream, |st| {
        if let Err(e) = body(st) {
            err_slot = Some(e);
            return Err(infernix_core::error::CoreError::InvalidArgument(
                "cuda graph body failed".into(),
            ));
        }
        Ok(())
    });
    if let Some(e) = err_slot {
        dg.warm_key = None;
        return Err(e);
    }
    let exec = graph?.instantiate()?;
    exec.launch(stream)?;
    dg.cached = Some(DecodeGraphCache { key, exec });
    Ok(())
}

impl Qwen3_5Model {
    pub(crate) fn run_t1_graphed_to_logits(
        &self,
        ctx: &CudaContext,
        stream: &CudaStream,
        state: &mut Qwen3_5State,
        tok: i32,
        apply_ablate: bool,
    ) -> ModelResult<()> {
        let cfg = &self.config.text;
        let (h, v) = (cfg.hidden_size as usize, cfg.vocab_size as usize);
        state
            .scratch
            .ensure_forward_with_logits(ctx, stream, 1, 1, h, v)?;
        gather_embeddings_bf16_async(
            &self.cache,
            ctx,
            stream,
            &self.weights.token_embedding,
            &[tok],
            &mut state.scratch.tok_i32,
            &mut state.scratch.pinned_tok,
            &mut state.scratch.pinned_embed,
            &mut state.scratch.hidden_bf16,
            h,
            v,
        )?;
        ForwardScratch::upload_i32_async(
            &mut state.scratch.pos1_i32,
            &mut state.scratch.pinned_pos1,
            ctx,
            stream,
            &[state.past_len as i32],
        )?;
        let (num_splits, key) = prepare_decode_graph_key(ctx, cfg, state, apply_ablate)?;
        let pos_ptr = state.scratch.pos1_i32.as_device_ptr();
        let mut dg = std::mem::take(&mut state.decode_graph);
        let res = execute_or_capture_t1_graph(stream, &mut dg, key, |st| {
            self.run_layers_body(
                ctx,
                st,
                state,
                1,
                false,
                apply_ablate,
                Some((pos_ptr, num_splits)),
            )?;
            self.project_logits_only(ctx, st, state, 1, true)?;
            Ok(state.scratch.alloc_epoch)
        });
        state.decode_graph = dg;
        res?;
        state.past_len += 1;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_layers_body(
        &self,
        ctx: &CudaContext,
        stream: &CudaStream,
        state: &mut Qwen3_5State,
        t: usize,
        has_pos3: bool,
        apply_ablate: bool,
        pos_dev_splits: Option<(CUdeviceptr, usize)>,
    ) -> ModelResult<()> {
        let ex = GpuExec {
            cache: &self.cache,
            ctx,
            stream,
        };
        let cfg = &self.config.text;
        let h = cfg.hidden_size as usize;
        let sc = &mut state.scratch;

        for (layer_idx, layer) in self.weights.layers.iter().enumerate() {
            ex.rmsnorm(
                &sc.hidden_bf16,
                layer.input_norm.direct_ptr()?,
                &sc.normed_bf16,
                t,
                h,
                cfg.rms_norm_eps,
                RmsEpilogue::Offset,
            )?;
            let compact = cfg.compact_layer_indices[layer_idx] as usize;
            let hidden_ptr = sc.hidden_bf16.as_device_ptr();
            let mix_added = match &layer.mixer {
                MixerWeights::Attention(aw) => run_qwen3_5_attention_into(
                    ex,
                    cfg,
                    aw,
                    &mut state.kv_layers[compact],
                    sc,
                    has_pos3,
                    state.past_len,
                    t,
                    Some(hidden_ptr),
                    pos_dev_splits,
                )?,
                MixerWeights::Gdn(gw) => {
                    let g = cfg.gdn.unwrap();
                    let dims = GdnRunDims {
                        key_heads: g.linear_num_key_heads as usize,
                        key_dim: g.linear_key_head_dim as usize,
                        value_heads: g.linear_num_value_heads as usize,
                        value_dim: g.linear_value_head_dim as usize,
                        rms_norm_eps: cfg.rms_norm_eps,
                        a_direct: false,
                        sigmoid_gate: false,
                    };
                    let normed_ptr = sc.normed_bf16.as_device_ptr();
                    let out_ptr = sc.mix_out_bf16.as_device_ptr();
                    run_gdn_layer_into(
                        ex,
                        gw,
                        &mut state.gdn_layers[compact],
                        sc,
                        dims,
                        normed_ptr,
                        t,
                        out_ptr,
                        Some(hidden_ptr),
                    )?
                }
            };
            if !mix_added {
                ex.residual_add(&sc.hidden_bf16, &sc.mix_out_bf16, &sc.hidden_bf16, t * h)?;
            }
            if apply_ablate && let Some(cut) = &layer.ablate_cut {
                direction_cut_bf16(
                    ex.cache,
                    ctx,
                    stream,
                    sc.hidden_bf16.as_device_ptr(),
                    cut.unit_dir_f32.as_device_ptr(),
                    t,
                    h,
                    cut.alpha,
                )?;
            }

            ex.rmsnorm(
                &sc.hidden_bf16,
                layer.post_attention_norm.direct_ptr()?,
                &sc.normed_bf16,
                t,
                h,
                cfg.rms_norm_eps,
                RmsEpilogue::Offset,
            )?;
            match (&layer.ffn, cfg.ffn) {
                (FfnWeights::Dense(mlp), FfnConfig::Dense(dc)) => {
                    let added = run_swiglu_mlp_fused(
                        ex.cache,
                        ctx,
                        stream,
                        sc.normed_bf16.as_device_ptr(),
                        mlp,
                        t,
                        dc.intermediate_size as usize,
                        0.0,
                        0.0,
                        &mut sc.mlp_gate_bf16,
                        &mut sc.mlp_up_bf16,
                        &mut sc.mlp_act_bf16,
                        sc.ffn_out_bf16.as_device_ptr(),
                        Some(sc.hidden_bf16.as_device_ptr()),
                    )?;
                    if !added {
                        ex.residual_add(&sc.hidden_bf16, &sc.ffn_out_bf16, &sc.hidden_bf16, t * h)?;
                    }
                }
                (FfnWeights::Moe(mw), FfnConfig::Moe(mc)) => {
                    let sh = SharedMoeBranch {
                        mlp: mw.shared.mlp.clone(),
                        score_gate: Some(mw.shared_score.clone()),
                    };
                    let opts = MoeDispatchOptions {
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
                        ctx,
                        stream,
                        sc.normed_bf16.as_device_ptr(),
                        &mw.router,
                        None,
                        &mw.experts,
                        Some(&sh),
                        opts,
                        t,
                        sc.ffn_out_bf16.as_device_ptr(),
                    )?;
                    ex.residual_add(&sc.hidden_bf16, &sc.ffn_out_bf16, &sc.hidden_bf16, t * h)?;
                }
                _ => unreachable!("validated matching FFN weights/config"),
            }
        }
        Ok(())
    }

    pub(crate) fn project_logits_only(
        &self,
        ctx: &CudaContext,
        stream: &CudaStream,
        state: &mut Qwen3_5State,
        t: usize,
        last_only: bool,
    ) -> ModelResult<()> {
        let ex = GpuExec {
            cache: &self.cache,
            ctx,
            stream,
        };
        let cfg = &self.config.text;
        let h = cfg.hidden_size as usize;
        let sc = &mut state.scratch;
        let logits_rows = if last_only { 1 } else { t };
        if last_only && t > 1 {
            let last_hidden_ptr = sc.hidden_bf16.as_device_ptr() + ((t - 1) * h * 2) as u64;
            rmsnorm_bf16(
                ex.cache,
                ctx,
                stream,
                last_hidden_ptr,
                self.weights.final_norm.direct_ptr()?,
                None,
                sc.normed_bf16.as_device_ptr(),
                1,
                h,
                cfg.rms_norm_eps,
                RmsEpilogue::Offset,
            )?;
        } else {
            ex.rmsnorm(
                &sc.hidden_bf16,
                self.weights.final_norm.direct_ptr()?,
                &sc.normed_bf16,
                t,
                h,
                cfg.rms_norm_eps,
                RmsEpilogue::Offset,
            )?;
        }
        ex.project_f32(
            &self.weights.output_head,
            &sc.normed_bf16,
            logits_rows,
            &sc.logits_f32,
        )?;
        Ok(())
    }
}
