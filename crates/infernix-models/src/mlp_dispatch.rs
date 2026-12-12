//! Shared dense SwiGLU MLP dispatch helpers (`linear_swiglu`, TC prefill, and `linear_add` fusion).

use infernix_core::cuda::{CUdeviceptr, CudaContext, CudaStream, DeviceBuffer};
use infernix_core::tuning::with_active_tuning;
use infernix_core::weight::{QType, QuantLayout, WeightGeometry, weight_geometry};
use infernix_ops::KernelCache;
use infernix_ops::adapters::tanh_softcap_bf16;
use infernix_ops::elementwise::{silu_and_mul_bf16, swiglu_packed_bf16};
use infernix_ops::linear::{LinearOutDType, linear};
use infernix_ops::linear_tc::{linear_add, linear_pair, linear_swiglu};

use crate::error::ModelResult;
use crate::forward_scratch::ForwardScratch;
use crate::moe_dispatch::ExpertWeights;
use crate::weights_loader::{DeviceWeight, DeviceWeightBacking};

fn supports_quant_ops(geom: &WeightGeometry) -> bool {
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

pub(crate) fn fused_gate_up_geom(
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
                || !supports_quant_ops(g_geom)
            {
                return None;
            }
            Some((*g_parent, g_geom.clone()))
        }
        _ => None,
    }
}

pub(crate) fn can_linear_add(down: &DeviceWeight) -> Option<(CUdeviceptr, &WeightGeometry)> {
    if down.lora.is_some() || down.activation_policy.is_some() {
        return None;
    }
    match &down.backing {
        DeviceWeightBacking::Direct { device_ptr, geom }
            if (geom.layout == QuantLayout::Contiguous && geom.format == QType::Bf16)
                || supports_quant_ops(geom) =>
        {
            Some((*device_ptr, geom))
        }
        _ => None,
    }
}

pub(crate) fn can_gdn_ab_packed(
    a: &DeviceWeight,
    b: &DeviceWeight,
    vh: usize,
) -> Option<(CUdeviceptr, WeightGeometry)> {
    if a.lora.is_some()
        || b.lora.is_some()
        || a.activation_policy.is_some()
        || b.activation_policy.is_some()
    {
        return None;
    }
    match (&a.backing, &b.backing) {
        (
            DeviceWeightBacking::QuantizedRowSlice {
                parent_ptr: a_ptr,
                parent_geom: a_geom,
                row_offset: 0,
                rows: a_rows,
                cols: a_cols,
            },
            DeviceWeightBacking::QuantizedRowSlice {
                parent_ptr: b_ptr,
                parent_geom: b_geom,
                row_offset: b_off,
                rows: b_rows,
                cols: b_cols,
            },
        ) if a_ptr == b_ptr
            && *a_rows == vh
            && *b_off == vh
            && *b_rows == vh
            && a_cols == b_cols
            && a_geom.shape == [(2 * vh) as u64, *a_cols as u64]
            && a_geom.format == b_geom.format
            && a_geom.layout == b_geom.layout
            && ((a_geom.layout == QuantLayout::Contiguous && a_geom.format == QType::Bf16)
                || supports_quant_ops(a_geom)) =>
        {
            Some((*a_ptr, a_geom.clone()))
        }
        _ => None,
    }
}

/// Fuses two matching `Direct` projections into `linear_pair` for small `M`, falling back otherwise.
#[allow(clippy::too_many_arguments)]
pub(crate) fn project_pair_or_separate(
    cache: &KernelCache,
    ctx: &CudaContext,
    stream: &CudaStream,
    x_bf16: CUdeviceptr,
    a: &DeviceWeight,
    b: &DeviceWeight,
    m_rows: usize,
    out1: CUdeviceptr,
    out2: CUdeviceptr,
) -> ModelResult<()> {
    let tiled_min_m = with_active_tuning(|t| t.ops.tiled_min_m.max(1));
    if m_rows < tiled_min_m
        && a.lora.is_none()
        && b.lora.is_none()
        && a.activation_policy.is_none()
        && b.activation_policy.is_none()
        && let (
            DeviceWeightBacking::Direct {
                device_ptr: p1,
                geom: g1,
            },
            DeviceWeightBacking::Direct {
                device_ptr: p2,
                geom: g2,
            },
        ) = (&a.backing, &b.backing)
        && g1.format == g2.format
        && g1.layout == g2.layout
        && g1.shape == g2.shape
        && ((g1.layout == QuantLayout::Contiguous && g1.format == QType::Bf16)
            || supports_quant_ops(g1))
    {
        linear_pair(
            cache,
            ctx,
            stream,
            x_bf16,
            *p1,
            g1,
            *p2,
            g2,
            m_rows,
            out1,
            out2,
            LinearOutDType::Bf16,
        )?;
        return Ok(());
    }
    a.project(
        cache,
        ctx,
        stream,
        x_bf16,
        m_rows,
        out1,
        LinearOutDType::Bf16,
    )?;
    b.project(
        cache,
        ctx,
        stream,
        x_bf16,
        m_rows,
        out2,
        LinearOutDType::Bf16,
    )?;
    Ok(())
}

/// Projects `w` directly into `residual_ptr` via `linear_add` when supported, returning `true` if added.
#[allow(clippy::too_many_arguments)]
pub(crate) fn project_or_linear_add(
    cache: &KernelCache,
    ctx: &CudaContext,
    stream: &CudaStream,
    w: &DeviceWeight,
    x_bf16: CUdeviceptr,
    m_rows: usize,
    out_ptr: CUdeviceptr,
    residual_ptr: Option<CUdeviceptr>,
) -> ModelResult<bool> {
    if let Some(res_ptr) = residual_ptr
        && let Some((w_ptr, w_geom)) = can_linear_add(w)
    {
        linear_add(
            cache,
            ctx,
            stream,
            x_bf16,
            w_ptr,
            w_geom,
            m_rows,
            res_ptr,
            LinearOutDType::Bf16,
        )?;
        return Ok(true);
    }
    w.project(
        cache,
        ctx,
        stream,
        x_bf16,
        m_rows,
        out_ptr,
        LinearOutDType::Bf16,
    )?;
    Ok(false)
}

/// Evaluates SwiGLU FFN using caller-owned scratch buffers without synchronizing `stream`.
/// Uses Tensor Core `linear` + `swiglu_packed_bf16` for prefill (`M >= tiled_min_m`) and single-kernel
/// `linear_swiglu` for decode (`M < tiled_min_m`), plus `linear_add` residual fusion for Direct BF16/quant `down`.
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
        if tokens >= with_active_tuning(|t| t.ops.tiled_min_m) && ctx.info().cc_major >= 8 {
            ForwardScratch::ensure_bytes_on_stream(gate_buf, ctx, stream, act_bytes * 2)?;
            linear(
                cache,
                ctx,
                stream,
                x_bf16,
                gu_ptr,
                &gu_geom,
                tokens,
                gate_buf.as_device_ptr(),
                LinearOutDType::Bf16,
            )?;
            swiglu_packed_bf16(
                cache,
                ctx,
                stream,
                gate_buf.as_device_ptr(),
                act_buf.as_device_ptr(),
                tokens,
                intermediate,
            )?;
        } else {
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
        }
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
