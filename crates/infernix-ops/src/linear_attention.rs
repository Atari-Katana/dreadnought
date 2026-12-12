//! Host dispatch wrappers for linear-attention ops: causal conv1d+SiLU,
//! Gated DeltaNet gating, and exact sequential FP32 GDN state recurrence.

use std::ffi::c_void;

use infernix_core::cuda::{CUdeviceptr, CudaContext, CudaStream};
use infernix_core::tuning::with_active_tuning;

use crate::error::{OpsError, OpsResult};
use crate::kernel_cache::{KernelCache, grid_1d};

const KERNEL_SRC: &str = include_str!("../kernels/linear_attention.cu");
const MOD_NAME: &str = "linear_attention.cu";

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
    let block = with_active_tuning(|t| t.ops.linear_attn_block_threads);
    // SAFETY: Caller supplies valid `[tokens, channels]`, `[4, channels]`, `[3, channels]` BF16 buffers.
    unsafe {
        f_out.launch(
            [grid_1d(total, block), 1, 1],
            [block, 1, 1],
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
            [grid_1d(channels, block), 1, 1],
            [block, 1, 1],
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
    let block = with_active_tuning(|t| t.ops.linear_attn_block_threads);
    // SAFETY: Valid `[tokens, heads]` and `[heads]` device buffers.
    unsafe {
        func.launch(
            [grid_1d(total, block), 1, 1],
            [block, 1, 1],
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
    if d_k == 128 {
        let func = module.function("gated_delta_rule_dk128_f32_kernel")?;
        let (mut pq, mut pk, mut pv, mut pg, mut pb, mut pst, mut po) =
            (q, k, v, g, beta, state_inout, out);
        let mut params: [*mut c_void; 10] = [
            (&mut pq as *mut CUdeviceptr).cast(),
            (&mut pk as *mut CUdeviceptr).cast(),
            (&mut pv as *mut CUdeviceptr).cast(),
            (&mut pg as *mut CUdeviceptr).cast(),
            (&mut pb as *mut CUdeviceptr).cast(),
            (&mut pst as *mut CUdeviceptr).cast(),
            (&mut po as *mut CUdeviceptr).cast(),
            (&mut h_u32 as *mut u32).cast(),
            (&mut t_u32 as *mut u32).cast(),
            (&mut dv_u32 as *mut u32).cast(),
        ];
        let grid_y = u32::try_from(d_v.div_ceil(32).max(1)).map_err(|_| {
            OpsError::InvalidShape("gated_delta_rule d_v grid overflows u32".into())
        })?;
        // SAFETY: Caller provides valid `[tokens, heads, 128/d_v]` and `[heads, 128, d_v]` FP32 buffers.
        unsafe { func.launch([h_u32, grid_y, 1], [32, 1, 1], 0, stream, &mut params) }?;
        return Ok(());
    }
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
    let (gdn_min, gdn_max) = with_active_tuning(|t| (t.ops.gdn_block_min, t.ops.gdn_block_max));
    let block_x = (d_v as u32).clamp(gdn_min, gdn_max);
    // SAFETY: Caller provides valid `[tokens, heads, d_k/d_v]` and `[heads, d_k, d_v]` FP32 buffers.
    unsafe { func.launch([h_u32, 1, 1], [block_x, 1, 1], 0, stream, &mut params) }?;
    Ok(())
}

/// Fused GDN depthwise `k=4` causal conv1d + SiLU + in-place state update reading separate `q/k/v` inputs
/// and outputting BF16 `q/k` and FP32 `v`.
#[allow(clippy::too_many_arguments)]
pub fn gdn_conv1d_silu_direct(
    cache: &KernelCache,
    ctx: &CudaContext,
    stream: &CudaStream,
    q_in: CUdeviceptr,
    k_in: CUdeviceptr,
    v_in: CUdeviceptr,
    weight_4xc: CUdeviceptr,
    state_inout_3xc: CUdeviceptr,
    q_conv_bf16: CUdeviceptr,
    k_conv_bf16: CUdeviceptr,
    v_conv_f32: CUdeviceptr,
    kw: usize,
    vw: usize,
    tokens: usize,
) -> OpsResult<()> {
    if kw == 0 || vw == 0 || tokens == 0 {
        return Err(OpsError::InvalidShape(
            "gdn_conv1d_silu_direct: zero dimension".into(),
        ));
    }
    let cc = 2usize * kw + vw;
    let mut kw_u32 = u32::try_from(kw)
        .map_err(|_| OpsError::InvalidShape("gdn_conv1d kw overflows u32".into()))?;
    let mut vw_u32 = u32::try_from(vw)
        .map_err(|_| OpsError::InvalidShape("gdn_conv1d vw overflows u32".into()))?;
    let mut t_u32 = u32::try_from(tokens)
        .map_err(|_| OpsError::InvalidShape("gdn_conv1d tokens overflows u32".into()))?;
    let module = cache.get_or_compile(ctx, MOD_NAME, KERNEL_SRC)?;
    let func = module.function("gdn_conv1d_silu_direct_kernel")?;
    let (mut pq, mut pk, mut pv, mut pw, mut pst, mut pqo, mut pko, mut pvo) = (
        q_in,
        k_in,
        v_in,
        weight_4xc,
        state_inout_3xc,
        q_conv_bf16,
        k_conv_bf16,
        v_conv_f32,
    );
    let mut params: [*mut c_void; 11] = [
        (&mut pq as *mut CUdeviceptr).cast(),
        (&mut pk as *mut CUdeviceptr).cast(),
        (&mut pv as *mut CUdeviceptr).cast(),
        (&mut pw as *mut CUdeviceptr).cast(),
        (&mut pst as *mut CUdeviceptr).cast(),
        (&mut pqo as *mut CUdeviceptr).cast(),
        (&mut pko as *mut CUdeviceptr).cast(),
        (&mut pvo as *mut CUdeviceptr).cast(),
        (&mut kw_u32 as *mut u32).cast(),
        (&mut vw_u32 as *mut u32).cast(),
        (&mut t_u32 as *mut u32).cast(),
    ];
    let block = with_active_tuning(|t| t.ops.linear_attn_block_threads);
    // SAFETY: Caller supplies valid GDN conv1d device buffers.
    unsafe {
        func.launch(
            [grid_1d(cc, block), 1, 1],
            [block, 1, 1],
            0,
            stream,
            &mut params,
        )
    }?;
    Ok(())
}

/// Fused L2 norm + GQA head repeat + scale (`1/sqrt(k_dim)` on Q) + BF16->F32 cast for GDN Q/K.
#[allow(clippy::too_many_arguments)]
pub fn gdn_qk_norm_repeat_f32(
    cache: &KernelCache,
    ctx: &CudaContext,
    stream: &CudaStream,
    q_conv_bf16: CUdeviceptr,
    k_conv_bf16: CUdeviceptr,
    q_out_f32: CUdeviceptr,
    k_out_f32: CUdeviceptr,
    tokens: usize,
    kh: usize,
    vh: usize,
    kd: usize,
    q_scale: f32,
    eps: f32,
) -> OpsResult<()> {
    if tokens == 0 || kh == 0 || vh == 0 || kd == 0 || !vh.is_multiple_of(kh) {
        return Err(OpsError::InvalidShape(
            "gdn_qk_norm_repeat_f32 invalid shape".into(),
        ));
    }
    let mut t_u32 =
        u32::try_from(tokens).map_err(|_| OpsError::InvalidShape("tokens overflows u32".into()))?;
    let mut kh_u32 =
        u32::try_from(kh).map_err(|_| OpsError::InvalidShape("kh overflows u32".into()))?;
    let mut vh_u32 =
        u32::try_from(vh).map_err(|_| OpsError::InvalidShape("vh overflows u32".into()))?;
    let mut kd_u32 =
        u32::try_from(kd).map_err(|_| OpsError::InvalidShape("kd overflows u32".into()))?;
    let (mut qs, mut ep) = (q_scale, eps);
    let warps = 2usize * tokens * kh;
    let threads = warps * 32;
    let block = with_active_tuning(|t| t.ops.linear_attn_block_threads.max(32));
    let module = cache.get_or_compile(ctx, MOD_NAME, KERNEL_SRC)?;
    let func = module.function("gdn_qk_norm_repeat_f32_kernel")?;
    let (mut pqi, mut pki, mut pqo, mut pko) = (q_conv_bf16, k_conv_bf16, q_out_f32, k_out_f32);
    let mut params: [*mut c_void; 10] = [
        (&mut pqi as *mut CUdeviceptr).cast(),
        (&mut pki as *mut CUdeviceptr).cast(),
        (&mut pqo as *mut CUdeviceptr).cast(),
        (&mut pko as *mut CUdeviceptr).cast(),
        (&mut t_u32 as *mut u32).cast(),
        (&mut kh_u32 as *mut u32).cast(),
        (&mut vh_u32 as *mut u32).cast(),
        (&mut kd_u32 as *mut u32).cast(),
        (&mut qs as *mut f32).cast(),
        (&mut ep as *mut f32).cast(),
    ];
    // SAFETY: Caller provides valid GDN conv output and expanded FP32 output device buffers.
    unsafe {
        func.launch(
            [grid_1d(threads, block), 1, 1],
            [block, 1, 1],
            0,
            stream,
            &mut params,
        )
    }?;
    Ok(())
}
