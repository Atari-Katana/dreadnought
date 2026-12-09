//! Shared Gated DeltaNet (GDN) linear-attention layer executor used by Qwen3.5 and Qwen4.

use infernix_core::cuda::{CudaContext, DeviceBuffer};
use infernix_ops::linear_attention::{
    causal_conv1d_silu_bf16, gated_delta_rule_f32, gdn_gating_f32,
};
use infernix_ops::norm_rope::RmsEpilogue;

use crate::error::ModelResult;
use crate::gpu_exec::GpuExec;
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

/// Executes one GDN layer (`conv1d+SiLU` -> L2 norm -> GQA repeat -> GDN recurrence -> gated norm -> O).
pub fn run_gdn_layer(
    ex: GpuExec<'_>,
    w: &GdnWeights,
    st: &mut GdnLayerState,
    dims: GdnRunDims,
    normed: &DeviceBuffer,
    t: usize,
    out: &DeviceBuffer,
) -> ModelResult<()> {
    let (kh, kd, vh, vd) = (
        dims.key_heads,
        dims.key_dim,
        dims.value_heads,
        dims.value_dim,
    );
    let (kw, vw, cc) = (kh * kd, vh * vd, 2 * kh * kd + vh * vd);

    let q = ex.alloc_bf16(t * kw)?;
    let k = ex.alloc_bf16(t * kw)?;
    let v = ex.alloc_bf16(t * vw)?;
    let z = ex.alloc_bf16(t * vw)?;
    let a = ex.alloc_bf16(t * vh)?;
    let b = ex.alloc_bf16(t * vh)?;
    ex.project(&w.query, normed, t, &q)?;
    ex.project(&w.key, normed, t, &k)?;
    ex.project(&w.value, normed, t, &v)?;
    ex.project(&w.z, normed, t, &z)?;
    ex.project(&w.a_projection, normed, t, &a)?;
    ex.project(&w.b_projection, normed, t, &b)?;

    let qkv = ex.alloc_bf16(t * cc)?;
    ex.scatter_2d(&q, &qkv, t, kw, cc, 0)?;
    ex.scatter_2d(&k, &qkv, t, kw, cc, kw)?;
    ex.scatter_2d(&v, &qkv, t, vw, cc, 2 * kw)?;

    let conv_out = ex.alloc_bf16(t * cc)?;
    causal_conv1d_silu_bf16(
        ex.cache,
        ex.ctx,
        ex.stream,
        qkv.as_device_ptr(),
        w.convolution.direct_ptr()?,
        st.conv_bf16.as_device_ptr(),
        st.conv_bf16.as_device_ptr(),
        conv_out.as_device_ptr(),
        cc,
        t,
    )?;
    ex.slice_2d(&conv_out, &q, t, cc, kw, 0)?;
    ex.slice_2d(&conv_out, &k, t, cc, kw, kw)?;
    ex.slice_2d(&conv_out, &v, t, cc, vw, 2 * kw)?;

    ex.l2norm(&q, t * kh, kd, 1e-6)?;
    ex.l2norm(&k, t * kh, kd, 1e-6)?;

    let q_exp = ex.alloc_bf16(t * vh * kd)?;
    let k_exp = ex.alloc_bf16(t * vh * kd)?;
    ex.repeat_scale(&q, &q_exp, t, kh, vh, kd, 1.0 / (kd as f32).sqrt())?;
    ex.repeat_scale(&k, &k_exp, t, kh, vh, kd, 1.0)?;

    let (q_f32, k_f32, v_f32) = (
        ex.alloc_f32(t * vh * kd)?,
        ex.alloc_f32(t * vh * kd)?,
        ex.alloc_f32(t * vw)?,
    );
    let (g_f32, beta_f32, out_f32) = (
        ex.alloc_f32(t * vh)?,
        ex.alloc_f32(t * vh)?,
        ex.alloc_f32(t * vw)?,
    );
    ex.to_f32(&q_exp, &q_f32, t * vh * kd)?;
    ex.to_f32(&k_exp, &k_f32, t * vh * kd)?;
    ex.to_f32(&v, &v_f32, t * vw)?;

    gdn_gating_f32(
        ex.cache,
        ex.ctx,
        ex.stream,
        a.as_device_ptr(),
        b.as_device_ptr(),
        w.a_log.direct_ptr()?,
        w.dt_bias.direct_ptr()?,
        g_f32.as_device_ptr(),
        beta_f32.as_device_ptr(),
        vh,
        t,
        dims.a_direct,
    )?;
    gated_delta_rule_f32(
        ex.cache,
        ex.ctx,
        ex.stream,
        q_f32.as_device_ptr(),
        k_f32.as_device_ptr(),
        v_f32.as_device_ptr(),
        g_f32.as_device_ptr(),
        beta_f32.as_device_ptr(),
        st.recurrent_f32.as_device_ptr(),
        out_f32.as_device_ptr(),
        vh,
        t,
        kd,
        vd,
    )?;

    let y_bf16 = ex.alloc_bf16(t * vw)?;
    ex.to_bf16(&out_f32, &y_bf16, t * vw)?;
    let ep = if dims.sigmoid_gate {
        RmsEpilogue::SigmoidGated
    } else {
        RmsEpilogue::Gated
    };
    ex.rmsnorm_z(
        &y_bf16,
        w.norm.direct_ptr()?,
        &z,
        &y_bf16,
        t * vh,
        vd,
        dims.rms_norm_eps,
        ep,
    )?;
    ex.project(&w.output, &y_bf16, t, out)?;
    ex.stream.synchronize()?;
    Ok(())
}
