//! Host dispatch wrappers for linear-attention ops: causal conv1d+SiLU,
//! Gated DeltaNet gating, and exact sequential FP32 GDN state recurrence.

use std::ffi::c_void;

use infernix_core::cuda::{CUdeviceptr, CudaContext, CudaStream};

use crate::error::{OpsError, OpsResult};
use crate::kernel_cache::{KernelCache, grid_1d};

const KERNEL_SRC: &str = include_str!("../kernels/linear_attention.cu");
const MOD_NAME: &str = "linear_attention.cu";
const BLOCK: u32 = 256;

/// Applies depthwise `k=4` causal convolution with SiLU activation (`[tokens, channels]`) and
/// updates 3-step recurrent convolution state (`[3, channels]`).
#[allow(clippy::too_many_arguments)]
pub fn causal_conv1d_silu_bf16(
    cache: &KernelCache,
    ctx: &CudaContext,
    stream: &CudaStream,
    x: CUdeviceptr,
    weight_4xc: CUdeviceptr,
    state_in_3xc: CUdeviceptr,
    state_out_3xc: CUdeviceptr,
    out: CUdeviceptr,
    channels: usize,
    tokens: usize,
) -> OpsResult<()> {
    if channels == 0 || tokens == 0 {
        return Err(OpsError::InvalidShape(
            "causal_conv1d_silu_bf16: zero dimension".into(),
        ));
    }
    let mut c_u32 = u32::try_from(channels)
        .map_err(|_| OpsError::InvalidShape("causal_conv1d channels overflows u32".into()))?;
    let mut t_u32 = u32::try_from(tokens)
        .map_err(|_| OpsError::InvalidShape("causal_conv1d tokens overflows u32".into()))?;
    let total = tokens
        .checked_mul(channels)
        .ok_or_else(|| OpsError::InvalidShape("causal_conv1d element overflow".into()))?;

    let module = cache.get_or_compile(ctx, MOD_NAME, KERNEL_SRC)?;
    let f_out = module.function("causal_conv1d_silu_out_kernel")?;
    let (mut px, mut pw, mut psi, mut pso, mut po) =
        (x, weight_4xc, state_in_3xc, state_out_3xc, out);
    let mut params_out: [*mut c_void; 6] = [
        (&mut px as *mut CUdeviceptr).cast(),
        (&mut pw as *mut CUdeviceptr).cast(),
        (&mut psi as *mut CUdeviceptr).cast(),
        (&mut po as *mut CUdeviceptr).cast(),
        (&mut c_u32 as *mut u32).cast(),
        (&mut t_u32 as *mut u32).cast(),
    ];
    // SAFETY: Caller supplies valid `[tokens, channels]`, `[4, channels]`, `[3, channels]` BF16 buffers.
    unsafe {
        f_out.launch(
            [grid_1d(total, BLOCK), 1, 1],
            [BLOCK, 1, 1],
            0,
            stream,
            &mut params_out,
        )
    }?;

    let f_state = module.function("causal_conv1d_state_next_kernel")?;
    let mut params_st: [*mut c_void; 5] = [
        (&mut px as *mut CUdeviceptr).cast(),
        (&mut psi as *mut CUdeviceptr).cast(),
        (&mut pso as *mut CUdeviceptr).cast(),
        (&mut c_u32 as *mut u32).cast(),
        (&mut t_u32 as *mut u32).cast(),
    ];
    // SAFETY: Stream ordering ensures output read completes before `state_out` is written even if aliased to `state_in`.
    unsafe {
        f_state.launch(
            [grid_1d(channels, BLOCK), 1, 1],
            [BLOCK, 1, 1],
            0,
            stream,
            &mut params_st,
        )
    }?;
    Ok(())
}

/// Evaluates GDN decay `g` and update `beta` per head/token matching `gdn_gate_values.cuh`.
#[allow(clippy::too_many_arguments)]
pub fn gdn_gating_f32(
    cache: &KernelCache,
    ctx: &CudaContext,
    stream: &CudaStream,
    a_bf16: CUdeviceptr,
    b_bf16: CUdeviceptr,
    a_log_f32: CUdeviceptr,
    dt_bias_f32: CUdeviceptr,
    g_out_f32: CUdeviceptr,
    beta_out_f32: CUdeviceptr,
    heads: usize,
    tokens: usize,
    a_direct: bool,
) -> OpsResult<()> {
    if heads == 0 || tokens == 0 {
        return Err(OpsError::InvalidShape(
            "gdn_gating_f32: zero dimension".into(),
        ));
    }
    let mut h_u32 = u32::try_from(heads)
        .map_err(|_| OpsError::InvalidShape("gdn_gating heads overflows u32".into()))?;
    let total = tokens
        .checked_mul(heads)
        .ok_or_else(|| OpsError::InvalidShape("gdn_gating element overflow".into()))?;
    let mut total_u64 = total as u64;
    let mut direct_i32 = i32::from(a_direct);

    let module = cache.get_or_compile(ctx, MOD_NAME, KERNEL_SRC)?;
    let func = module.function("gdn_gating_f32_kernel")?;
    let (mut pa, mut pb, mut pal, mut pdb, mut pg, mut pbeta) = (
        a_bf16,
        b_bf16,
        a_log_f32,
        dt_bias_f32,
        g_out_f32,
        beta_out_f32,
    );
    let mut params: [*mut c_void; 9] = [
        (&mut pa as *mut CUdeviceptr).cast(),
        (&mut pb as *mut CUdeviceptr).cast(),
        (&mut pal as *mut CUdeviceptr).cast(),
        (&mut pdb as *mut CUdeviceptr).cast(),
        (&mut pg as *mut CUdeviceptr).cast(),
        (&mut pbeta as *mut CUdeviceptr).cast(),
        (&mut h_u32 as *mut u32).cast(),
        (&mut total_u64 as *mut u64).cast(),
        (&mut direct_i32 as *mut i32).cast(),
    ];
    // SAFETY: Valid `[tokens, heads]` and `[heads]` device buffers.
    unsafe {
        func.launch(
            [grid_1d(total, BLOCK), 1, 1],
            [BLOCK, 1, 1],
            0,
            stream,
            &mut params,
        )
    }?;
    Ok(())
}

/// Evaluates exact FP32 Gated DeltaNet state recurrence across `tokens` sequentially per head.
#[allow(clippy::too_many_arguments)]
pub fn gated_delta_rule_f32(
    cache: &KernelCache,
    ctx: &CudaContext,
    stream: &CudaStream,
    q: CUdeviceptr,
    k: CUdeviceptr,
    v: CUdeviceptr,
    g: CUdeviceptr,
    beta: CUdeviceptr,
    state_inout: CUdeviceptr,
    out: CUdeviceptr,
    heads: usize,
    tokens: usize,
    d_k: usize,
    d_v: usize,
) -> OpsResult<()> {
    if heads == 0 || tokens == 0 || d_k == 0 || d_v == 0 || d_k > 512 {
        return Err(OpsError::InvalidShape(format!(
            "gated_delta_rule_f32 invalid shape heads={heads} tokens={tokens} d_k={d_k} d_v={d_v} (d_k <= 512)"
        )));
    }
    let mut h_u32 = heads as u32;
    let mut t_u32 = u32::try_from(tokens)
        .map_err(|_| OpsError::InvalidShape("gated_delta_rule tokens overflows u32".into()))?;
    let mut dk_u32 = d_k as u32;
    let mut dv_u32 = u32::try_from(d_v)
        .map_err(|_| OpsError::InvalidShape("gated_delta_rule d_v overflows u32".into()))?;

    let module = cache.get_or_compile(ctx, MOD_NAME, KERNEL_SRC)?;
    let func = module.function("gated_delta_rule_f32_kernel")?;
    let (mut pq, mut pk, mut pv, mut pg, mut pb, mut pst, mut po) =
        (q, k, v, g, beta, state_inout, out);
    let mut params: [*mut c_void; 11] = [
        (&mut pq as *mut CUdeviceptr).cast(),
        (&mut pk as *mut CUdeviceptr).cast(),
        (&mut pv as *mut CUdeviceptr).cast(),
        (&mut pg as *mut CUdeviceptr).cast(),
        (&mut pb as *mut CUdeviceptr).cast(),
        (&mut pst as *mut CUdeviceptr).cast(),
        (&mut po as *mut CUdeviceptr).cast(),
        (&mut h_u32 as *mut u32).cast(),
        (&mut t_u32 as *mut u32).cast(),
        (&mut dk_u32 as *mut u32).cast(),
        (&mut dv_u32 as *mut u32).cast(),
    ];
    let block_x = (d_v.min(256) as u32).max(32);
    // SAFETY: Caller provides valid `[tokens, heads, d_k/d_v]` and `[heads, d_k, d_v]` FP32 buffers.
    unsafe { func.launch([h_u32, 1, 1], [block_x, 1, 1], 0, stream, &mut params) }?;
    Ok(())
}
