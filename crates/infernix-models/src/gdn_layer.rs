//! Shared Gated DeltaNet (GDN) linear-attention layer executor used by Qwen3.5 and Qwen4.

use infernix_core::cuda::{CUdeviceptr, CudaContext, CudaStream, DeviceBuffer};
use infernix_ops::linear::LinearOutDType;
use infernix_ops::linear_attention::{
    gated_delta_rule_f32, gdn_conv1d_silu_direct, gdn_gating_f32, gdn_qk_norm_repeat_f32,
};
use infernix_ops::mixer_proj::gdn_gating_proj;
use infernix_ops::norm_rope::{RmsEpilogue, rmsnorm_f32_to_bf16};

use crate::error::ModelResult;
use crate::forward_scratch::ForwardScratch;
use crate::gpu_exec::GpuExec;
use crate::mlp_dispatch::{can_gdn_ab_packed, project_or_linear_add, project_pair_or_separate};
use crate::weights_loader::DeviceWeight;

/// Per-GDN-layer recurrent state (`conv[3, conv_channels]` BF16 + `state[v_heads, k_dim, v_dim]` FP32).
pub struct GdnLayerState {
    pub conv_bf16: DeviceBuffer,
    pub recurrent_f32: DeviceBuffer,
}

impl GdnLayerState {
    pub fn alloc(
        ctx: &CudaContext,
        conv_channels: usize,
        v_heads: usize,
        k_dim: usize,
        v_dim: usize,
    ) -> ModelResult<Self> {
        let mut conv_bf16 = DeviceBuffer::alloc(ctx, 3 * conv_channels * 2)?;
        let mut recurrent_f32 = DeviceBuffer::alloc(ctx, v_heads * k_dim * v_dim * 4)?;
        conv_bf16.memset_zero()?;
        recurrent_f32.memset_zero()?;
        Ok(Self {
            conv_bf16,
            recurrent_f32,
        })
    }

    pub fn reset(&mut self) -> ModelResult<()> {
        self.conv_bf16.memset_zero()?;
        self.recurrent_f32.memset_zero()?;
        Ok(())
    }

    pub fn reset_async(&mut self, stream: &CudaStream) -> ModelResult<()> {
        self.conv_bf16.memset_zero_async(stream)?;
        self.recurrent_f32.memset_zero_async(stream)?;
        Ok(())
    }
}

/// Reusable GPU-resident backup of per-layer GDN state for zero-PCIe speculative rollback.
pub struct GdnDeviceBackup {
    layers: Vec<(DeviceBuffer, DeviceBuffer)>,
}

/// Snapshots all GDN layer states asynchronously on `stream` into reusable device buffers.
pub fn capture_gdn_device_backup(
    ctx: &CudaContext,
    stream: &CudaStream,
    src: &[GdnLayerState],
    backup: &mut Option<GdnDeviceBackup>,
) -> ModelResult<()> {
    let matches_shape = backup.as_ref().is_some_and(|b| {
        b.layers.len() == src.len()
            && b.layers.iter().zip(src.iter()).all(|((bc, br), s)| {
                bc.bytes() == s.conv_bf16.bytes() && br.bytes() == s.recurrent_f32.bytes()
            })
    });
    if !matches_shape {
        let mut layers = Vec::with_capacity(src.len());
        for s in src {
            layers.push((
                DeviceBuffer::alloc(ctx, s.conv_bf16.bytes())?,
                DeviceBuffer::alloc(ctx, s.recurrent_f32.bytes())?,
            ));
        }
        *backup = Some(GdnDeviceBackup { layers });
    }
    let dst = backup.as_mut().expect("just initialized GdnDeviceBackup");
    for ((bc, br), s) in dst.layers.iter_mut().zip(src.iter()) {
        bc.copy_from_device_async(&s.conv_bf16, s.conv_bf16.bytes(), stream)?;
        br.copy_from_device_async(&s.recurrent_f32, s.recurrent_f32.bytes(), stream)?;
    }
    Ok(())
}

/// Restores all GDN layer states asynchronously on `stream` from `backup`.
pub fn restore_gdn_device_backup(
    stream: &CudaStream,
    dst: &mut [GdnLayerState],
    backup: &GdnDeviceBackup,
) -> ModelResult<()> {
    for (s, (bc, br)) in dst.iter_mut().zip(backup.layers.iter()) {
        s.conv_bf16
            .copy_from_device_async(bc, s.conv_bf16.bytes(), stream)?;
        s.recurrent_f32
            .copy_from_device_async(br, s.recurrent_f32.bytes(), stream)?;
    }
    Ok(())
}

/// Shared GDN parameter bundle across Qwen3.5 and Qwen4 architectures.
pub struct GdnWeights {
    pub query: DeviceWeight,
    pub key: DeviceWeight,
    pub value: DeviceWeight,
    pub z: DeviceWeight,
    pub a_projection: DeviceWeight,
    pub b_projection: DeviceWeight,
    pub a_log: DeviceWeight,
    pub dt_bias: DeviceWeight,
    pub convolution: DeviceWeight,
    pub norm: DeviceWeight,
    pub output: DeviceWeight,
}

#[derive(Debug, Clone, Copy)]
pub struct GdnRunDims {
    pub key_heads: usize,
    pub key_dim: usize,
    pub value_heads: usize,
    pub value_dim: usize,
    pub rms_norm_eps: f32,
    pub a_direct: bool,
    pub sigmoid_gate: bool,
}

/// Executes one GDN layer using caller-owned reusable `ForwardScratch` without syncing `stream`.
#[allow(clippy::too_many_arguments)]
pub fn run_gdn_layer(
    ex: GpuExec<'_>,
    w: &GdnWeights,
    st: &mut GdnLayerState,
    sc: &mut ForwardScratch,
    dims: GdnRunDims,
    normed_ptr: CUdeviceptr,
    t: usize,
    out_ptr: CUdeviceptr,
) -> ModelResult<()> {
    run_gdn_layer_into(ex, w, st, sc, dims, normed_ptr, t, out_ptr, None)?;
    Ok(())
}

/// Executes one GDN layer, optionally fusing its output projection directly into `residual_ptr`.
/// Returns `true` when `residual_ptr` was already updated via `linear_add`.
#[allow(clippy::too_many_arguments)]
pub fn run_gdn_layer_into(
    ex: GpuExec<'_>,
    w: &GdnWeights,
    st: &mut GdnLayerState,
    sc: &mut ForwardScratch,
    dims: GdnRunDims,
    normed_ptr: CUdeviceptr,
    t: usize,
    out_ptr: CUdeviceptr,
    residual_ptr: Option<CUdeviceptr>,
) -> ModelResult<bool> {
    let (kh, kd, vh, vd) = (
        dims.key_heads,
        dims.key_dim,
        dims.value_heads,
        dims.value_dim,
    );
    let (kw, vw) = (kh * kd, vh * vd);
    sc.ensure_gdn(ex.ctx, ex.stream, t, kw, vw, vh, kd)?;

    let (pq, pk, pv, pz, pa, pb) = (
        sc.gdn_q_bf16.as_device_ptr(),
        sc.gdn_k_bf16.as_device_ptr(),
        sc.gdn_v_bf16.as_device_ptr(),
        sc.gdn_z_bf16.as_device_ptr(),
        sc.gdn_a_bf16.as_device_ptr(),
        sc.gdn_b_bf16.as_device_ptr(),
    );
    project_pair_or_separate(
        ex.cache, ex.ctx, ex.stream, normed_ptr, &w.query, &w.key, t, pq, pk,
    )?;
    project_pair_or_separate(
        ex.cache, ex.ctx, ex.stream, normed_ptr, &w.value, &w.z, t, pv, pz,
    )?;

    if !dims.a_direct
        && let Some((ab_ptr, ab_geom)) = can_gdn_ab_packed(&w.a_projection, &w.b_projection, vh)
    {
        gdn_gating_proj(
            ex.cache,
            ex.ctx,
            ex.stream,
            normed_ptr,
            ab_ptr,
            &ab_geom,
            w.a_log.direct_ptr()?,
            w.dt_bias.direct_ptr()?,
            sc.gdn_g_f32.as_device_ptr(),
            sc.gdn_beta_f32.as_device_ptr(),
            t,
            vh,
        )?;
    } else {
        w.a_projection.project(
            ex.cache,
            ex.ctx,
            ex.stream,
            normed_ptr,
            t,
            pa,
            LinearOutDType::Bf16,
        )?;
        w.b_projection.project(
            ex.cache,
            ex.ctx,
            ex.stream,
            normed_ptr,
            t,
            pb,
            LinearOutDType::Bf16,
        )?;
        gdn_gating_f32(
            ex.cache,
            ex.ctx,
            ex.stream,
            pa,
            pb,
            w.a_log.direct_ptr()?,
            w.dt_bias.direct_ptr()?,
            sc.gdn_g_f32.as_device_ptr(),
            sc.gdn_beta_f32.as_device_ptr(),
            vh,
            t,
            dims.a_direct,
        )?;
    }

    let q_conv_ptr = sc.gdn_conv_bf16.as_device_ptr();
    let k_conv_ptr = q_conv_ptr + (t * kw * 2) as u64;
    gdn_conv1d_silu_direct(
        ex.cache,
        ex.ctx,
        ex.stream,
        pq,
        pk,
        pv,
        w.convolution.direct_ptr()?,
        st.conv_bf16.as_device_ptr(),
        q_conv_ptr,
        k_conv_ptr,
        sc.gdn_v_f32.as_device_ptr(),
        kw,
        vw,
        t,
    )?;
    gdn_qk_norm_repeat_f32(
        ex.cache,
        ex.ctx,
        ex.stream,
        q_conv_ptr,
        k_conv_ptr,
        sc.gdn_q_f32.as_device_ptr(),
        sc.gdn_k_f32.as_device_ptr(),
        t,
        kh,
        vh,
        kd,
        1.0 / (kd as f32).sqrt(),
        1e-6,
    )?;

    gated_delta_rule_f32(
        ex.cache,
        ex.ctx,
        ex.stream,
        sc.gdn_q_f32.as_device_ptr(),
        sc.gdn_k_f32.as_device_ptr(),
        sc.gdn_v_f32.as_device_ptr(),
        sc.gdn_g_f32.as_device_ptr(),
        sc.gdn_beta_f32.as_device_ptr(),
        st.recurrent_f32.as_device_ptr(),
        sc.gdn_out_f32.as_device_ptr(),
        vh,
        t,
        kd,
        vd,
    )?;

    let ep = if dims.sigmoid_gate {
        RmsEpilogue::SigmoidGated
    } else {
        RmsEpilogue::Gated
    };
    rmsnorm_f32_to_bf16(
        ex.cache,
        ex.ctx,
        ex.stream,
        sc.gdn_out_f32.as_device_ptr(),
        w.norm.direct_ptr()?,
        Some(pz),
        sc.gdn_y_bf16.as_device_ptr(),
        t * vh,
        vd,
        dims.rms_norm_eps,
        ep,
    )?;
    project_or_linear_add(
        ex.cache,
        ex.ctx,
        ex.stream,
        &w.output,
        sc.gdn_y_bf16.as_device_ptr(),
        t,
        out_ptr,
        residual_ptr,
    )
}
