//! Shared Qwen3.5 full-attention layer executor with paired Q/gate and K/V projection
//! plus optional residual `linear_add` fusion.

use infernix_core::cuda::CUdeviceptr;
use infernix_ops::norm_rope::RmsEpilogue;

use crate::error::ModelResult;
use crate::forward_scratch::ForwardScratch;
use crate::gpu_exec::GpuExec;
use crate::kv_state::PagedKvLayer;
use crate::mlp_dispatch::{project_or_linear_add, project_pair_or_separate};
use crate::qwen3_5_config::TextConfig;
use crate::qwen3_5_weights::AttentionWeights;

/// Executes one Qwen3.5 full-attention layer, optionally fusing its output projection into `residual_ptr`.
#[allow(clippy::too_many_arguments)]
pub fn run_qwen3_5_attention_into(
    ex: GpuExec<'_>,
    cfg: &TextConfig,
    w: &AttentionWeights,
    kv: &mut PagedKvLayer,
    sc: &mut ForwardScratch,
    has_pos3: bool,
    past_len: usize,
    t: usize,
    residual_ptr: Option<CUdeviceptr>,
    pos_dev_splits: Option<(CUdeviceptr, usize)>,
) -> ModelResult<bool> {
    let a = cfg.attention.unwrap();
    let rc = cfg.rope_parameters.as_ref().unwrap();
    let (nh, nkv, hd) = (
        a.num_attention_heads as usize,
        a.num_key_value_heads as usize,
        a.head_dim as usize,
    );
    let (qw, kw) = (nh * hd, nkv * hd);
    sc.ensure_attn(ex.ctx, ex.stream, t, qw, kw)?;

    let normed = sc.normed_bf16.as_device_ptr();
    project_pair_or_separate(
        ex.cache,
        ex.ctx,
        ex.stream,
        normed,
        &w.query,
        &w.gate,
        t,
        sc.q_bf16.as_device_ptr(),
        sc.gate_bf16.as_device_ptr(),
    )?;
    project_pair_or_separate(
        ex.cache,
        ex.ctx,
        ex.stream,
        normed,
        &w.key,
        &w.value,
        t,
        sc.k_bf16.as_device_ptr(),
        sc.v_bf16.as_device_ptr(),
    )?;

    ex.rmsnorm(
        &sc.q_bf16,
        w.query_norm.direct_ptr()?,
        &sc.q_bf16,
        t * nh,
        hd,
        cfg.rms_norm_eps,
        RmsEpilogue::Offset,
    )?;
    ex.rmsnorm(
        &sc.k_bf16,
        w.key_norm.direct_ptr()?,
        &sc.k_bf16,
        t * nkv,
        hd,
        cfg.rms_norm_eps,
        RmsEpilogue::Offset,
    )?;
    ex.apply_rope(
        &sc.pos1_i32,
        has_pos3.then_some(&sc.pos3_i32),
        &sc.q_bf16,
        &sc.k_bf16,
        t,
        nh,
        nkv,
        hd,
        rc.rotary_dim as usize,
        rc.rope_theta,
        rc.mrope_section,
    )?;

    match pos_dev_splits {
        Some((pos_ptr, num_splits)) => kv.append_and_attend_pos_dev(
            ex.cache,
            ex.ctx,
            ex.stream,
            sc.q_bf16.as_device_ptr(),
            sc.k_bf16.as_device_ptr(),
            sc.v_bf16.as_device_ptr(),
            sc.attn_bf16.as_device_ptr(),
            pos_ptr,
            t,
            nh,
            1.0 / (hd as f32).sqrt(),
            0,
            None,
            num_splits,
        )?,
        None => kv.append_and_attend(
            ex.cache,
            ex.ctx,
            ex.stream,
            sc.q_bf16.as_device_ptr(),
            sc.k_bf16.as_device_ptr(),
            sc.v_bf16.as_device_ptr(),
            sc.attn_bf16.as_device_ptr(),
            past_len,
            t,
            nh,
            1.0 / (hd as f32).sqrt(),
            0,
            None,
        )?,
    }
    ex.sigmoid_mul(&sc.attn_bf16, &sc.gate_bf16, &sc.attn_bf16, t * qw)?;
    project_or_linear_add(
        ex.cache,
        ex.ctx,
        ex.stream,
        &w.output,
        sc.attn_bf16.as_device_ptr(),
        t,
        sc.mix_out_bf16.as_device_ptr(),
        residual_ptr,
    )
}
