//! Shared SwiGLU Dense FFN and Sparse MoE GPU dispatch helpers across model families.

use infernix_core::cuda::{CUdeviceptr, CudaContext, CudaStream, DeviceBuffer};
use infernix_core::weight::{QType, QuantLayout, WeightGeometry, weight_geometry};
use infernix_ops::KernelCache;
use infernix_ops::adapters::tanh_softcap_bf16;
use infernix_ops::elementwise::{residual_add_bf16, silu_and_mul_bf16};
use infernix_ops::linear::LinearOutDType;
use infernix_ops::linear_tc::{linear_add, linear_swiglu};
use infernix_ops::moe_sampling::{moe_router_topk_f32, moe_weighted_combine_bf16};
use infernix_ops::stream_mix::sigmoid_scalar_scale_add_bf16;

use crate::error::{ModelError, ModelResult};
use crate::forward_scratch::ForwardScratch;
use crate::weights_loader::{DeviceWeight, DeviceWeightBacking};

/// Single expert `(gate, up, down)` weight triplet.
#[derive(Clone)]
pub struct ExpertWeights {
    pub gate: DeviceWeight,
    pub up: DeviceWeight,
    pub down: DeviceWeight,
}

fn supports_quant_swiglu(geom: &WeightGeometry) -> bool {
    use QType::*;
    use QuantLayout::*;
    matches!(
        (geom.layout, geom.format),
        (RowScale, Fp8E4M3FnRowBf16 | Fp8E4M3FnRowF32)
            | (G32ScaleRows16, Fp8E4M3FnG32E8M0)
            | (
                RowSplit,
                Q2G64Fp16 | Q4G64Fp16 | Q5G64Fp16 | Q6G64Fp16 | Q8G32Fp16
            )
            | (BlockScaleK16M128x4, Nvfp4 | Nvfp4Mul)
            | (Rg16, Nvfp4Mul)
    )
}

fn fused_gate_up_geom(
    gate: &DeviceWeight,
    up: &DeviceWeight,
    intermediate: usize,
) -> Option<(CUdeviceptr, WeightGeometry)> {
    if gate.lora.is_some() || up.lora.is_some() {
        return None;
    }
    match (&gate.backing, &up.backing) {
        (
            DeviceWeightBacking::Direct {
                device_ptr: g_ptr,
                geom: g_geom,
            },
            DeviceWeightBacking::Direct {
                device_ptr: u_ptr,
                geom: u_geom,
            },
        ) => {
            if g_geom.layout != QuantLayout::Contiguous
                || g_geom.format != QType::Bf16
                || u_geom.layout != QuantLayout::Contiguous
                || u_geom.format != QType::Bf16
                || g_geom.shape != u_geom.shape
                || g_geom.shape.len() != 2
                || g_geom.shape[0] as usize != intermediate
            {
                return None;
            }
            let k = g_geom.shape[1];
            let expected_u =
                g_ptr.checked_add((intermediate as u64).checked_mul(k)?.checked_mul(2)?)?;
            if *u_ptr != expected_u || (*g_ptr & 1) != 0 {
                return None;
            }
            let gu_geom = weight_geometry(
                QType::Bf16,
                QuantLayout::Contiguous,
                &[(2 * intermediate) as u64, k],
            )
            .ok()?;
            Some((*g_ptr, gu_geom))
        }
        (
            DeviceWeightBacking::QuantizedRowSlice {
                parent_ptr: g_parent,
                parent_geom: g_geom,
                row_offset: g_off,
                rows: g_rows,
                cols: g_cols,
            },
            DeviceWeightBacking::QuantizedRowSlice {
                parent_ptr: u_parent,
                parent_geom: u_geom,
                row_offset: u_off,
                rows: u_rows,
                cols: u_cols,
            },
        ) => {
            let expected_shape = [(2 * intermediate) as u64, *g_cols as u64];
            if g_parent != u_parent
                || *g_off != 0
                || *u_off != intermediate
                || *g_rows != intermediate
                || *u_rows != intermediate
                || g_cols != u_cols
                || g_geom.shape != expected_shape
                || u_geom.shape != expected_shape
                || u_geom.format != g_geom.format
                || u_geom.layout != g_geom.layout
                || !supports_quant_swiglu(g_geom)
            {
                return None;
            }
            Some((*g_parent, g_geom.clone()))
        }
        _ => None,
    }
}

fn can_linear_add(down: &DeviceWeight) -> Option<(CUdeviceptr, &WeightGeometry)> {
    if down.lora.is_some() {
        return None;
    }
    match &down.backing {
        DeviceWeightBacking::Direct { device_ptr, geom }
            if geom.layout == QuantLayout::Contiguous && geom.format == QType::Bf16 =>
        {
            Some((*device_ptr, geom))
        }
        _ => None,
    }
}

/// Evaluates SwiGLU FFN using caller-owned scratch buffers without synchronizing `stream`.
/// Dispatches `linear_swiglu` when `gate`/`up` form an adjacent contiguous BF16 pair without
/// softcap or LoRA, and `linear_add` directly into `resid_inout_bf16` when `down` is contiguous
/// BF16 without LoRA. Returns `true` iff `resid_inout_bf16` was updated in-place.
#[allow(clippy::too_many_arguments)]
pub fn run_swiglu_mlp_fused(
    cache: &KernelCache,
    ctx: &CudaContext,
    stream: &CudaStream,
    x_bf16: CUdeviceptr,
    expert: &ExpertWeights,
    tokens: usize,
    intermediate: usize,
    gate_softcap: f32,
    up_softcap: f32,
    gate_buf: &mut DeviceBuffer,
    up_buf: &mut DeviceBuffer,
    act_buf: &mut DeviceBuffer,
    out_bf16: CUdeviceptr,
    resid_inout_bf16: Option<CUdeviceptr>,
) -> ModelResult<bool> {
    let act_bytes = tokens * intermediate * 2;
    ForwardScratch::ensure_bytes_on_stream(act_buf, ctx, stream, act_bytes)?;

    if gate_softcap <= 0.0
        && up_softcap <= 0.0
        && let Some((gu_ptr, gu_geom)) = fused_gate_up_geom(&expert.gate, &expert.up, intermediate)
    {
        linear_swiglu(
            cache,
            ctx,
            stream,
            x_bf16,
            gu_ptr,
            &gu_geom,
            tokens,
            act_buf.as_device_ptr(),
            LinearOutDType::Bf16,
        )?;
    } else {
        ForwardScratch::ensure_bytes_on_stream(gate_buf, ctx, stream, act_bytes)?;
        ForwardScratch::ensure_bytes_on_stream(up_buf, ctx, stream, act_bytes)?;
        expert.gate.project(
            cache,
            ctx,
            stream,
            x_bf16,
            tokens,
            gate_buf.as_device_ptr(),
            LinearOutDType::Bf16,
        )?;
        expert.up.project(
            cache,
            ctx,
            stream,
            x_bf16,
            tokens,
            up_buf.as_device_ptr(),
            LinearOutDType::Bf16,
        )?;
        if gate_softcap > 0.0 {
            tanh_softcap_bf16(
                cache,
                ctx,
                stream,
                gate_buf.as_device_ptr(),
                gate_buf.as_device_ptr(),
                tokens * intermediate,
                gate_softcap,
            )?;
        }
        if up_softcap > 0.0 {
            tanh_softcap_bf16(
                cache,
                ctx,
                stream,
                up_buf.as_device_ptr(),
                up_buf.as_device_ptr(),
                tokens * intermediate,
                up_softcap,
            )?;
        }
        silu_and_mul_bf16(
            cache,
            ctx,
            stream,
            gate_buf.as_device_ptr(),
            up_buf.as_device_ptr(),
            act_buf.as_device_ptr(),
            tokens * intermediate,
        )?;
    }

    if let Some(resid_ptr) = resid_inout_bf16
        && let Some((d_ptr, d_geom)) = can_linear_add(&expert.down)
    {
        linear_add(
            cache,
            ctx,
            stream,
            act_buf.as_device_ptr(),
            d_ptr,
            d_geom,
            tokens,
            resid_ptr,
            LinearOutDType::Bf16,
        )?;
        return Ok(true);
    }

    expert.down.project(
        cache,
        ctx,
        stream,
        act_buf.as_device_ptr(),
        tokens,
        out_bf16,
        LinearOutDType::Bf16,
    )?;
    Ok(false)
}

/// Evaluates SwiGLU FFN: `out = down(silu(softcap(gate(x))) * softcap(up(x)))` (softcap <= 0 disables).
#[allow(clippy::too_many_arguments)]
pub fn run_swiglu_mlp(
    cache: &KernelCache,
    ctx: &CudaContext,
    stream: &CudaStream,
    x_bf16: CUdeviceptr,
    expert: &ExpertWeights,
    tokens: usize,
    intermediate: usize,
    gate_softcap: f32,
    up_softcap: f32,
    out_bf16: CUdeviceptr,
) -> ModelResult<()> {
    let mut gate_buf = DeviceBuffer::alloc(ctx, 0)?;
    let mut up_buf = DeviceBuffer::alloc(ctx, 0)?;
    let mut act_buf = DeviceBuffer::alloc(ctx, tokens * intermediate * 2)?;
    let _ = run_swiglu_mlp_fused(
        cache,
        ctx,
        stream,
        x_bf16,
        expert,
        tokens,
        intermediate,
        gate_softcap,
        up_softcap,
        &mut gate_buf,
        &mut up_buf,
        &mut act_buf,
        out_bf16,
        None,
    )?;
    stream.synchronize()?;
    Ok(())
}

/// Optional shared expert attached to a sparse MoE layer.
#[derive(Clone)]
pub struct SharedMoeBranch {
    pub mlp: ExpertWeights,
    pub score_gate: Option<DeviceWeight>,
}

/// Configuration knobs controlling router top-k selection and softcapping for MoE layers.
#[derive(Debug, Clone, Copy)]
pub struct MoeDispatchOptions {
    pub num_experts: usize,
    pub top_k: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub use_sigmoid: bool,
    pub renorm: bool,
    pub route_scale: f32,
    pub gate_softcap: f32,
    pub up_softcap: f32,
}

/// Executes sparse MoE on GPU: router -> top-k -> selected expert MLPs -> weighted combine (+ optional shared).
#[allow(clippy::too_many_arguments)]
pub fn run_sparse_moe(
    cache: &KernelCache,
    ctx: &CudaContext,
    stream: &CudaStream,
    x_bf16: CUdeviceptr,
    router: &DeviceWeight,
    router_bias_f32: Option<CUdeviceptr>,
    experts: &[ExpertWeights],
    shared: Option<&SharedMoeBranch>,
    opts: MoeDispatchOptions,
    tokens: usize,
    out_bf16: CUdeviceptr,
) -> ModelResult<()> {
    let logits_f32 = DeviceBuffer::alloc(ctx, tokens * opts.num_experts * 4)?;
    router.project(
        cache,
        ctx,
        stream,
        x_bf16,
        tokens,
        logits_f32.as_device_ptr(),
        LinearOutDType::F32,
    )?;

    let ids_buf = DeviceBuffer::alloc(ctx, tokens * opts.top_k * 4)?;
    let weights_buf = DeviceBuffer::alloc(ctx, tokens * opts.top_k * 4)?;
    moe_router_topk_f32(
        cache,
        ctx,
        stream,
        logits_f32.as_device_ptr(),
        router_bias_f32,
        ids_buf.as_device_ptr(),
        weights_buf.as_device_ptr(),
        tokens,
        opts.num_experts,
        opts.top_k,
        opts.use_sigmoid,
        opts.renorm,
    )?;
    stream.synchronize()?;

    let mut raw_ids = vec![0u8; tokens * opts.top_k * 4];
    ids_buf.copy_to_host(&mut raw_ids)?;
    let mut raw_w = vec![0u8; tokens * opts.top_k * 4];
    weights_buf.copy_to_host(&mut raw_w)?;

    let mut _scaled_buf = None;
    let weights_ptr = if (opts.route_scale - 1.0).abs() > 1e-7 {
        let mut scaled = Vec::with_capacity(tokens * opts.top_k * 4);
        for ch in raw_w.chunks_exact(4) {
            let v = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]) * opts.route_scale;
            scaled.extend_from_slice(&v.to_le_bytes());
        }
        let mut wb = DeviceBuffer::alloc(ctx, scaled.len())?;
        wb.copy_from_host(&scaled)?;
        _scaled_buf = Some(wb);
        _scaled_buf
            .as_ref()
            .expect("scaled weights")
            .as_device_ptr()
    } else {
        weights_buf.as_device_ptr()
    };

    run_routed_gather(
        cache,
        ctx,
        stream,
        x_bf16,
        &raw_ids,
        weights_ptr,
        experts,
        shared,
        opts,
        tokens,
        out_bf16,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_routed_gather(
    cache: &KernelCache,
    ctx: &CudaContext,
    stream: &CudaStream,
    x_bf16: CUdeviceptr,
    raw_ids: &[u8],
    weights_ptr: CUdeviceptr,
    experts: &[ExpertWeights],
    shared: Option<&SharedMoeBranch>,
    opts: MoeDispatchOptions,
    tokens: usize,
    out_bf16: CUdeviceptr,
) -> ModelResult<()> {
    let slot_elems = tokens * opts.top_k * opts.hidden_size;
    let expert_outs = DeviceBuffer::alloc(ctx, slot_elems * 2)?;
    let row_bytes = opts.hidden_size * 2;

    for (slot_idx, ch) in raw_ids.chunks_exact(4).enumerate() {
        let eid = usize::try_from(i32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]))
            .map_err(|_| ModelError::InvalidInput("negative routed expert index".into()))?;
        let exp = experts
            .get(eid)
            .ok_or_else(|| ModelError::InvalidInput(format!("routed expert {eid} out of range")))?;
        let t = slot_idx / opts.top_k;
        let tok_x = x_bf16 + (t * row_bytes) as u64;
        let slot_ptr = expert_outs.as_device_ptr() + (slot_idx * row_bytes) as u64;
        run_swiglu_mlp(
            cache,
            ctx,
            stream,
            tok_x,
            exp,
            1,
            opts.intermediate_size,
            opts.gate_softcap,
            opts.up_softcap,
            slot_ptr,
        )?;
    }

    moe_weighted_combine_bf16(
        cache,
        ctx,
        stream,
        expert_outs.as_device_ptr(),
        weights_ptr,
        out_bf16,
        tokens,
        opts.top_k,
        opts.hidden_size,
    )?;

    if let Some(sh) = shared {
        let sh_out = DeviceBuffer::alloc(ctx, tokens * opts.hidden_size * 2)?;
        run_swiglu_mlp(
            cache,
            ctx,
            stream,
            x_bf16,
            &sh.mlp,
            tokens,
            sh.mlp.gate.dims_2d()?.0,
            0.0,
            0.0,
            sh_out.as_device_ptr(),
        )?;
        if let Some(sg) = &sh.score_gate {
            let sg_buf = DeviceBuffer::alloc(ctx, tokens * 2)?;
            sg.project(
                cache,
                ctx,
                stream,
                x_bf16,
                tokens,
                sg_buf.as_device_ptr(),
                LinearOutDType::Bf16,
            )?;
            sigmoid_scalar_scale_add_bf16(
                cache,
                ctx,
                stream,
                sh_out.as_device_ptr(),
                sg_buf.as_device_ptr(),
                out_bf16,
                tokens,
                opts.hidden_size,
            )?;
        } else {
            residual_add_bf16(
                cache,
                ctx,
                stream,
                out_bf16,
                sh_out.as_device_ptr(),
                out_bf16,
                tokens * opts.hidden_size,
            )?;
        }
    }
    stream.synchronize()?;
    Ok(())
}
