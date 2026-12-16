//! Activation Beacon interval compression and zero-training Sink/Register eviction for `Qwen3_5Model`.

use infernix_core::cuda::{CUdeviceptr, CudaContext, CudaStream};
use infernix_core::kv_format::KvCacheStorage;
use infernix_ops::beacon_attn::{beacon_stepwise_attention_bf16, rope_1d_q_only_bf16};
use infernix_ops::elementwise::{embed_gather_bf16, residual_add_bf16};
use infernix_ops::linear::{LinearOutDType, linear};
use infernix_ops::norm_rope::{RmsEpilogue, rope_1d_bf16};

use crate::beacon_weights::BeaconLayerWeights;
use crate::error::{ModelError, ModelResult};
use crate::forward_scratch::ForwardScratch;
use crate::gdn_layer::{GdnRunDims, run_gdn_layer_into};
use crate::gpu_exec::GpuExec;
use crate::kv_state::PagedKvLayer;
use crate::moe_dispatch::{
    MoeDispatchOptions, SharedMoeBranch, run_sparse_moe, run_swiglu_mlp_fused,
};
use crate::qwen3_5_config::{FfnConfig, TextConfig};
use crate::qwen3_5_forward::Qwen3_5Model;
use crate::qwen3_5_weights::{FfnWeights, MixerWeights, Qwen3_5State};

impl Qwen3_5Model {
    /// Evicts old middle KV slots via zero-training Sink/Register + Sliding Window retention across all
    /// attention layers without altering `state.logical_pos`. Returns updated `state.past_len`.
    pub fn evict_kv_with_sink(
        &self,
        ctx: &CudaContext,
        stream: &CudaStream,
        state: &mut Qwen3_5State,
        sink_tokens: usize,
        keep_recent: usize,
    ) -> ModelResult<usize> {
        let mut new_len = state.past_len;
        for kv in &state.kv_layers {
            new_len = kv.evict_with_sink(&self.cache, ctx, stream, state.past_len, sink_tokens, keep_recent)?;
        }
        if new_len != state.past_len {
            let evicted = state.past_len - new_len;
            state.past_len = new_len;
            state.rope_pos_offset += evicted;
            state.decode_graph.disabled = true;
        }
        Ok(new_len)
    }

    /// Processes `raw_tokens` (`1..=interval`) through frozen base layers, distills them into
    /// `k = ceil(raw_len / ratio)` learned beacon KV activations using `MHA^b` + stepwise-expansion
    /// mask + optional RoPE-free beacon keys, compacts out raw KV slots, and accumulates beacons.
    pub fn compress_interval_with_beacons(
        &self,
        ctx: &CudaContext,
        stream: &CudaStream,
        state: &mut Qwen3_5State,
        raw_tokens: &[i32],
        ratio: usize,
        apply_ablate: bool,
    ) -> ModelResult<usize> {
        let adapter = self.weights.beacon_adapter.as_ref().ok_or_else(|| {
            ModelError::InvalidInput(
                "Activation Beacon compression requires a loaded --beacon-adapter sidecar".into(),
            )
        })?;
        if raw_tokens.is_empty() || ratio < 2 {
            return Err(ModelError::InvalidInput(
                "compress_interval_with_beacons requires non-empty raw_tokens and ratio >= 2"
                    .into(),
            ));
        }
        if state
            .kv_layers
            .iter()
            .any(|kv| kv.storage != KvCacheStorage::BFloat16)
        {
            return Err(ModelError::InvalidInput(
                "Activation Beacon compression currently requires BF16 KV cache (--kv-format bf16)"
                    .into(),
            ));
        }

        let prev_beacons = state.beacon_kv_len;
        let logical_start = state.logical_pos();
        let raw_len = raw_tokens.len();
        let beacon_count = raw_len.div_ceil(ratio);
        for kv in &state.kv_layers {
            if prev_beacons + raw_len + beacon_count > kv.max_slots() {
                return Err(ModelError::InvalidInput(format!(
                    "KV capacity {} exceeded during beacon interval ({prev_beacons}+{raw_len}+{beacon_count})",
                    kv.max_slots()
                )));
            }
        }

        // 1. Frozen base pass on raw interval (fills physical KV [prev_beacons .. +raw_len) & advances GDN).
        self.forward_skip_logits(ctx, stream, state, raw_tokens, None, apply_ablate)?;

        // 2. Embed `beacon_count` copies of `<b_token>` `[1, H]` into `sc.hidden_bf16`.
        let cfg = &self.config.text;
        let attn = cfg.attention.unwrap();
        let rc = cfg.rope_parameters.as_ref().unwrap();
        let h = cfg.hidden_size as usize;
        let (nh, nkv, hd) = (
            attn.num_attention_heads as usize,
            attn.num_key_value_heads as usize,
            attn.head_dim as usize,
        );
        let (qw, kw) = (nh * hd, nkv * hd);
        let sc = &mut state.scratch;
        sc.ensure_forward(ctx, stream, beacon_count, h, cfg.vocab_size as usize)?;
        sc.ensure_attn(ctx, stream, beacon_count, qw, kw)?;

        let zero_ids = vec![0i32; beacon_count];
        ForwardScratch::upload_i32_async(
            &mut sc.tok_i32,
            &mut sc.pinned_tok,
            ctx,
            stream,
            &zero_ids,
        )?;
        embed_gather_bf16(
            &self.cache,
            ctx,
            stream,
            sc.tok_i32.as_device_ptr(),
            adapter.beacon_embedding.as_device_ptr(),
            sc.hidden_bf16.as_device_ptr(),
            beacon_count,
            h,
            1,
        )?;

        let q_positions: Vec<i32> = (0..beacon_count)
            .map(|qt| {
                let end = ((qt + 1) * ratio).min(raw_len);
                (logical_start + end - 1) as i32
            })
            .collect();
        ForwardScratch::upload_i32_async(
            &mut sc.pos1_i32,
            &mut sc.pinned_pos1,
            ctx,
            stream,
            &q_positions,
        )?;

        let ex = GpuExec {
            cache: &self.cache,
            ctx,
            stream,
        };
        let mut full_attn_idx = 0usize;
        for (layer_idx, layer) in self.weights.layers.iter().enumerate() {
            ex.rmsnorm(
                &sc.hidden_bf16,
                layer.input_norm.direct_ptr()?,
                &sc.normed_bf16,
                beacon_count,
                h,
                cfg.rms_norm_eps,
                RmsEpilogue::Offset,
            )?;
            let compact = cfg.compact_layer_indices[layer_idx] as usize;
            let hidden_ptr = sc.hidden_bf16.as_device_ptr();
            let added = match &layer.mixer {
                MixerWeights::Attention(_) => {
                    let bw = &adapter.layers[full_attn_idx];
                    full_attn_idx += 1;
                    run_beacon_mha_into(
                        ex,
                        cfg,
                        bw,
                        adapter.config.rope_free_beacon_keys,
                        &mut state.kv_layers[compact],
                        sc,
                        prev_beacons,
                        raw_len,
                        beacon_count,
                        ratio,
                        rc.rotary_dim as usize,
                        rc.rope_theta,
                        hidden_ptr,
                    )?
                }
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
                    run_gdn_layer_into(
                        ex,
                        gw,
                        &mut state.gdn_layers[compact],
                        sc,
                        dims,
                        sc.normed_bf16.as_device_ptr(),
                        beacon_count,
                        sc.mix_out_bf16.as_device_ptr(),
                        Some(hidden_ptr),
                    )?
                }
            };
            if !added {
                ex.residual_add(
                    &sc.hidden_bf16,
                    &sc.mix_out_bf16,
                    &sc.hidden_bf16,
                    beacon_count * h,
                )?;
            }

            ex.rmsnorm(
                &sc.hidden_bf16,
                layer.post_attention_norm.direct_ptr()?,
                &sc.normed_bf16,
                beacon_count,
                h,
                cfg.rms_norm_eps,
                RmsEpilogue::Offset,
            )?;
            run_frozen_beacon_ffn(ex, cfg, &layer.ffn, sc, beacon_count, h)?;
        }

        // 3. Compact `[prev_beacons + raw_len .. +beacon_count)` -> `[prev_beacons .. +beacon_count)`, discarding raw KV.
        for kv in &state.kv_layers {
            kv.compact_slots(
                &self.cache,
                ctx,
                stream,
                prev_beacons + raw_len,
                prev_beacons,
                beacon_count,
            )?;
        }

        state.beacon_kv_len = prev_beacons + beacon_count;
        state.past_len = state.beacon_kv_len;
        state.rope_pos_offset += raw_len - beacon_count;
        state.decode_graph.disabled = true;
        Ok(beacon_count)
    }
}

#[allow(clippy::too_many_arguments)]
fn run_beacon_mha_into(
    ex: GpuExec<'_>,
    cfg: &TextConfig,
    bw: &BeaconLayerWeights,
    rope_free_keys: bool,
    kv: &mut PagedKvLayer,
    sc: &mut ForwardScratch,
    prev_beacons: usize,
    raw_len: usize,
    t: usize,
    ratio: usize,
    rotary_dim: usize,
    rope_theta: f32,
    residual_ptr: CUdeviceptr,
) -> ModelResult<bool> {
    let attn = cfg.attention.unwrap();
    let (nh, nkv, hd) = (
        attn.num_attention_heads as usize,
        attn.num_key_value_heads as usize,
        attn.head_dim as usize,
    );
    let qw = nh * hd;
    let normed = sc.normed_bf16.as_device_ptr();

    linear(ex.cache, ex.ctx, ex.stream, normed, bw.q_proj.as_device_ptr(), &bw.q_geom, t, sc.q_bf16.as_device_ptr(), LinearOutDType::Bf16)?;
    linear(ex.cache, ex.ctx, ex.stream, normed, bw.k_proj.as_device_ptr(), &bw.k_geom, t, sc.k_bf16.as_device_ptr(), LinearOutDType::Bf16)?;
    linear(ex.cache, ex.ctx, ex.stream, normed, bw.v_proj.as_device_ptr(), &bw.v_geom, t, sc.v_bf16.as_device_ptr(), LinearOutDType::Bf16)?;
    if let Some((gbuf, ggeom)) = &bw.gate_proj {
        linear(ex.cache, ex.ctx, ex.stream, normed, gbuf.as_device_ptr(), ggeom, t, sc.gate_bf16.as_device_ptr(), LinearOutDType::Bf16)?;
    }
    if let Some(qn) = &bw.q_norm {
        ex.rmsnorm(&sc.q_bf16, qn.as_device_ptr(), &sc.q_bf16, t * nh, hd, cfg.rms_norm_eps, RmsEpilogue::Offset)?;
    }
    if let Some(kn) = &bw.k_norm {
        ex.rmsnorm(&sc.k_bf16, kn.as_device_ptr(), &sc.k_bf16, t * nkv, hd, cfg.rms_norm_eps, RmsEpilogue::Offset)?;
    }

    if rope_free_keys {
        rope_1d_q_only_bf16(ex.cache, ex.ctx, ex.stream, sc.pos1_i32.as_device_ptr(), sc.q_bf16.as_device_ptr(), t, nh, hd, rotary_dim, rope_theta)?;
    } else {
        rope_1d_bf16(ex.cache, ex.ctx, ex.stream, sc.pos1_i32.as_device_ptr(), sc.q_bf16.as_device_ptr(), Some(sc.k_bf16.as_device_ptr()), t, nh, nkv, hd, rotary_dim, rope_theta)?;
    }

    infernix_ops::attention_kv::kv_cache_append_bf16(
        ex.cache,
        ex.ctx,
        ex.stream,
        sc.k_bf16.as_device_ptr(),
        sc.v_bf16.as_device_ptr(),
        kv.k_cache.as_device_ptr(),
        kv.v_cache.as_device_ptr(),
        kv.page_table_i32.as_device_ptr(),
        prev_beacons + raw_len,
        t,
        nkv,
        hd,
    )?;

    beacon_stepwise_attention_bf16(
        ex.cache,
        ex.ctx,
        ex.stream,
        sc.q_bf16.as_device_ptr(),
        kv.k_cache.as_device_ptr(),
        kv.v_cache.as_device_ptr(),
        kv.page_table_i32.as_device_ptr(),
        sc.attn_bf16.as_device_ptr(),
        prev_beacons,
        raw_len,
        t,
        ratio,
        nh,
        nkv,
        hd,
        1.0 / (hd as f32).sqrt(),
    )?;

    if bw.gate_proj.is_some() {
        ex.sigmoid_mul(&sc.attn_bf16, &sc.gate_bf16, &sc.attn_bf16, t * qw)?;
    }
    linear(
        ex.cache,
        ex.ctx,
        ex.stream,
        sc.attn_bf16.as_device_ptr(),
        bw.o_proj.as_device_ptr(),
        &bw.o_geom,
        t,
        sc.mix_out_bf16.as_device_ptr(),
        LinearOutDType::Bf16,
    )?;
    residual_add_bf16(
        ex.cache,
        ex.ctx,
        ex.stream,
        residual_ptr,
        sc.mix_out_bf16.as_device_ptr(),
        residual_ptr,
        t * cfg.hidden_size as usize,
    )?;
    Ok(true)
}

fn run_frozen_beacon_ffn(
    ex: GpuExec<'_>,
    cfg: &TextConfig,
    ffn: &FfnWeights,
    sc: &mut ForwardScratch,
    t: usize,
    h: usize,
) -> ModelResult<()> {
    match (ffn, cfg.ffn) {
        (FfnWeights::Dense(mlp), FfnConfig::Dense(dc)) => {
            let added = run_swiglu_mlp_fused(
                ex.cache,
                ex.ctx,
                ex.stream,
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
                ex.ctx,
                ex.stream,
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
    Ok(())
}
