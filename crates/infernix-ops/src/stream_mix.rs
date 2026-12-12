//! Host dispatch wrappers for Hyper-Connection stream mixing, Block Attention
//! Residual blending, Inkling 2 message gates, and MoE shared-expert scaling.

use std::ffi::c_void;

use infernix_core::cuda::{CUdeviceptr, CudaContext, CudaStream};
use infernix_core::tuning::active_tuning;

use crate::error::{OpsError, OpsResult};
use crate::kernel_cache::{KernelCache, grid_1d};

const KERNEL_SRC: &str = include_str!("../kernels/stream_mix.cu");
const MOD_NAME: &str = "stream_mix.cu";

fn block() -> u32 {
    active_tuning().ops.stream_mix_block_threads
}

fn checked_mul_3(a: usize, b: usize, c: usize, label: &str) -> OpsResult<usize> {
    a.checked_mul(b)
        .and_then(|v| v.checked_mul(c))
        .ok_or_else(|| OpsError::InvalidShape(format!("{label}: size overflow")))
}

/// Evaluates Inkling 2 loop message gate `out = (1 - tanh(f)) * x + tanh(g) * m` in BF16.
#[allow(clippy::too_many_arguments)]
pub fn gated_blend_bf16(
    cache: &KernelCache,
    ctx: &CudaContext,
    stream: &CudaStream,
    x: CUdeviceptr,
    m: CUdeviceptr,
    f: CUdeviceptr,
    g: CUdeviceptr,
    out: CUdeviceptr,
    n: usize,
) -> OpsResult<()> {
    if n == 0 {
        return Err(OpsError::InvalidShape(
            "gated_blend_bf16: zero length".into(),
        ));
    }
    let mut n_u64 = n as u64;
    let module = cache.get_or_compile(ctx, MOD_NAME, KERNEL_SRC)?;
    let func = module.function("gated_blend_bf16_kernel")?;
    let (mut px, mut pm, mut pf, mut pg, mut po) = (x, m, f, g, out);
    let mut params: [*mut c_void; 6] = [
        (&mut px as *mut CUdeviceptr).cast(),
        (&mut pm as *mut CUdeviceptr).cast(),
        (&mut pf as *mut CUdeviceptr).cast(),
        (&mut pg as *mut CUdeviceptr).cast(),
        (&mut po as *mut CUdeviceptr).cast(),
        (&mut n_u64 as *mut u64).cast(),
    ];
    // SAFETY: Valid `n`-element BF16 buffers on device.
    unsafe {
        func.launch(
            [grid_1d(n, block()), 1, 1],
            [block(), 1, 1],
            0,
            stream,
            &mut params,
        )
    }?;
    Ok(())
}

/// Weighted sum across stream axis: `out[t, h] = sum_s weights[t, s] * streams[t, s, h]`.
#[allow(clippy::too_many_arguments)]
pub fn weighted_sum_streams_bf16(
    cache: &KernelCache,
    ctx: &CudaContext,
    stream: &CudaStream,
    streams: CUdeviceptr,
    weights_f32: CUdeviceptr,
    out: CUdeviceptr,
    tokens: usize,
    n_streams: usize,
    hidden: usize,
) -> OpsResult<()> {
    if tokens == 0 || n_streams == 0 || hidden == 0 {
        return Err(OpsError::InvalidShape(
            "weighted_sum_streams_bf16: zero dimension".into(),
        ));
    }
    let total = tokens
        .checked_mul(hidden)
        .ok_or_else(|| OpsError::InvalidShape("weighted_sum_streams_bf16 overflow".into()))?;
    let (mut t_u32, mut s_u32, mut h_u32) = (tokens as u32, n_streams as u32, hidden as u32);
    let module = cache.get_or_compile(ctx, MOD_NAME, KERNEL_SRC)?;
    let func = module.function("weighted_sum_streams_bf16_kernel")?;
    let (mut pstr, mut pw, mut po) = (streams, weights_f32, out);
    let mut params: [*mut c_void; 6] = [
        (&mut pstr as *mut CUdeviceptr).cast(),
        (&mut pw as *mut CUdeviceptr).cast(),
        (&mut po as *mut CUdeviceptr).cast(),
        (&mut t_u32 as *mut u32).cast(),
        (&mut s_u32 as *mut u32).cast(),
        (&mut h_u32 as *mut u32).cast(),
    ];
    // SAFETY: Valid stream/weight/out buffers on device.
    unsafe {
        func.launch(
            [grid_1d(total, block()), 1, 1],
            [block(), 1, 1],
            0,
            stream,
            &mut params,
        )
    }?;
    Ok(())
}

/// Injects `streams[t, s, h] += weights[t, s] * delta[t, h]` in-place.
#[allow(clippy::too_many_arguments)]
pub fn broadcast_streams_bf16(
    cache: &KernelCache,
    ctx: &CudaContext,
    stream: &CudaStream,
    delta: CUdeviceptr,
    weights_f32: CUdeviceptr,
    streams_inout: CUdeviceptr,
    tokens: usize,
    n_streams: usize,
    hidden: usize,
) -> OpsResult<()> {
    if tokens == 0 || n_streams == 0 || hidden == 0 {
        return Err(OpsError::InvalidShape(
            "broadcast_streams_bf16: zero dimension".into(),
        ));
    }
    let total = checked_mul_3(tokens, n_streams, hidden, "broadcast_streams_bf16")?;
    let (mut t_u32, mut s_u32, mut h_u32) = (tokens as u32, n_streams as u32, hidden as u32);
    let module = cache.get_or_compile(ctx, MOD_NAME, KERNEL_SRC)?;
    let func = module.function("broadcast_streams_bf16_kernel")?;
    let (mut pd, mut pw, mut pstr) = (delta, weights_f32, streams_inout);
    let mut params: [*mut c_void; 6] = [
        (&mut pd as *mut CUdeviceptr).cast(),
        (&mut pw as *mut CUdeviceptr).cast(),
        (&mut pstr as *mut CUdeviceptr).cast(),
        (&mut t_u32 as *mut u32).cast(),
        (&mut s_u32 as *mut u32).cast(),
        (&mut h_u32 as *mut u32).cast(),
    ];
    // SAFETY: Valid delta/weight/stream buffers on device.
    unsafe {
        func.launch(
            [grid_1d(total, block()), 1, 1],
            [block(), 1, 1],
            0,
            stream,
            &mut params,
        )
    }?;
    Ok(())
}

/// Initializes `[tokens, n_streams, hidden]` by replicating `src[tokens, hidden]` across all streams.
#[allow(clippy::too_many_arguments)]
pub fn init_streams_bf16(
    cache: &KernelCache,
    ctx: &CudaContext,
    stream: &CudaStream,
    src: CUdeviceptr,
    streams_out: CUdeviceptr,
    tokens: usize,
    n_streams: usize,
    hidden: usize,
) -> OpsResult<()> {
    if tokens == 0 || n_streams == 0 || hidden == 0 {
        return Err(OpsError::InvalidShape(
            "init_streams_bf16: zero dimension".into(),
        ));
    }
    let total = checked_mul_3(tokens, n_streams, hidden, "init_streams_bf16")?;
    let (mut t_u32, mut s_u32, mut h_u32) = (tokens as u32, n_streams as u32, hidden as u32);
    let module = cache.get_or_compile(ctx, MOD_NAME, KERNEL_SRC)?;
    let func = module.function("init_streams_bf16_kernel")?;
    let (mut ps, mut pstr) = (src, streams_out);
    let mut params: [*mut c_void; 5] = [
        (&mut ps as *mut CUdeviceptr).cast(),
        (&mut pstr as *mut CUdeviceptr).cast(),
        (&mut t_u32 as *mut u32).cast(),
        (&mut s_u32 as *mut u32).cast(),
        (&mut h_u32 as *mut u32).cast(),
    ];
    // SAFETY: Valid `[tokens, hidden]` and `[tokens, n_streams, hidden]` BF16 buffers.
    unsafe {
        func.launch(
            [grid_1d(total, block()), 1, 1],
            [block(), 1, 1],
            0,
            stream,
            &mut params,
        )
    }?;
    Ok(())
}

/// Qwen4 HC gate transform: `mix = bf16(silu(z[0:rank] / S))`, `inject = 2 * sigmoid(z[rank:rank+S] / S)`.
#[allow(clippy::too_many_arguments)]
pub fn hc_gates_bf16(
    cache: &KernelCache,
    ctx: &CudaContext,
    stream: &CudaStream,
    z_bf16: CUdeviceptr,
    mix_out_bf16: CUdeviceptr,
    inject_out_f32: Option<CUdeviceptr>,
    tokens: usize,
    rank: usize,
    n_streams: usize,
) -> OpsResult<()> {
    if tokens == 0 || rank == 0 || n_streams == 0 {
        return Err(OpsError::InvalidShape(
            "hc_gates_bf16: zero dimension".into(),
        ));
    }
    let z_cols = if inject_out_f32.is_some() {
        rank.checked_add(n_streams)
            .ok_or_else(|| OpsError::InvalidShape("hc_gates_bf16 rank+n_streams overflow".into()))?
    } else {
        rank
    };
    let total = tokens
        .checked_mul(z_cols)
        .ok_or_else(|| OpsError::InvalidShape("hc_gates_bf16 overflow".into()))?;
    let mut t_u32 =
        u32::try_from(tokens).map_err(|_| OpsError::InvalidShape("tokens overflows u32".into()))?;
    let mut r_u32 =
        u32::try_from(rank).map_err(|_| OpsError::InvalidShape("rank overflows u32".into()))?;
    let mut s_u32 = u32::try_from(n_streams)
        .map_err(|_| OpsError::InvalidShape("n_streams overflows u32".into()))?;
    let mut zc_u32 =
        u32::try_from(z_cols).map_err(|_| OpsError::InvalidShape("z_cols overflows u32".into()))?;
    let module = cache.get_or_compile(ctx, MOD_NAME, KERNEL_SRC)?;
    let func = module.function("hc_gates_bf16_kernel")?;
    let (mut pz, mut pm, mut pi) = (z_bf16, mix_out_bf16, inject_out_f32.unwrap_or(0));
    let mut params: [*mut c_void; 7] = [
        (&mut pz as *mut CUdeviceptr).cast(),
        (&mut pm as *mut CUdeviceptr).cast(),
        (&mut pi as *mut CUdeviceptr).cast(),
        (&mut t_u32 as *mut u32).cast(),
        (&mut r_u32 as *mut u32).cast(),
        (&mut s_u32 as *mut u32).cast(),
        (&mut zc_u32 as *mut u32).cast(),
    ];
    // SAFETY: Valid HC gate tensors on device.
    unsafe {
        func.launch(
            [grid_1d(total, block()), 1, 1],
            [block(), 1, 1],
            0,
            stream,
            &mut params,
        )
    }?;
    Ok(())
}

/// Qwen4 HC collapse: `out[t, d] = (1/S) * sum_s sigmoid(up[t, s, d]) * rn[t, s, d]`.
#[allow(clippy::too_many_arguments)]
pub fn hc_mix_collapse_bf16(
    cache: &KernelCache,
    ctx: &CudaContext,
    stream: &CudaStream,
    up_bf16: CUdeviceptr,
    rn_bf16: CUdeviceptr,
    out_bf16: CUdeviceptr,
    tokens: usize,
    n_streams: usize,
    hidden: usize,
) -> OpsResult<()> {
    if tokens == 0 || n_streams == 0 || hidden == 0 {
        return Err(OpsError::InvalidShape(
            "hc_mix_collapse_bf16: zero dimension".into(),
        ));
    }
    let total = tokens
        .checked_mul(hidden)
        .ok_or_else(|| OpsError::InvalidShape("hc_mix_collapse_bf16 overflow".into()))?;
    let (mut t_u32, mut s_u32, mut h_u32) = (tokens as u32, n_streams as u32, hidden as u32);
    let module = cache.get_or_compile(ctx, MOD_NAME, KERNEL_SRC)?;
    let func = module.function("hc_mix_collapse_bf16_kernel")?;
    let (mut pu, mut pr, mut po) = (up_bf16, rn_bf16, out_bf16);
    let mut params: [*mut c_void; 6] = [
        (&mut pu as *mut CUdeviceptr).cast(),
        (&mut pr as *mut CUdeviceptr).cast(),
        (&mut po as *mut CUdeviceptr).cast(),
        (&mut t_u32 as *mut u32).cast(),
        (&mut s_u32 as *mut u32).cast(),
        (&mut h_u32 as *mut u32).cast(),
    ];
    // SAFETY: Valid `[tokens, n_streams, hidden]` and `[tokens, hidden]` BF16 buffers.
    unsafe {
        func.launch(
            [grid_1d(total, block()), 1, 1],
            [block(), 1, 1],
            0,
            stream,
            &mut params,
        )
    }?;
    Ok(())
}

/// Adds `sigmoid(score_bf16[t]) * src[t, h]` in-place into `dst_inout[t, h]`.
#[allow(clippy::too_many_arguments)]
pub fn sigmoid_scalar_scale_add_bf16(
    cache: &KernelCache,
    ctx: &CudaContext,
    stream: &CudaStream,
    src: CUdeviceptr,
    score_bf16: CUdeviceptr,
    dst_inout: CUdeviceptr,
    tokens: usize,
    hidden: usize,
) -> OpsResult<()> {
    if tokens == 0 || hidden == 0 {
        return Err(OpsError::InvalidShape(
            "sigmoid_scalar_scale_add_bf16: zero dimension".into(),
        ));
    }
    let total = tokens
        .checked_mul(hidden)
        .ok_or_else(|| OpsError::InvalidShape("sigmoid_scalar_scale_add overflow".into()))?;
    let (mut t_u32, mut h_u32) = (tokens as u32, hidden as u32);
    let module = cache.get_or_compile(ctx, MOD_NAME, KERNEL_SRC)?;
    let func = module.function("sigmoid_scalar_scale_add_bf16_kernel")?;
    let (mut ps, mut psc, mut pd) = (src, score_bf16, dst_inout);
    let mut params: [*mut c_void; 5] = [
        (&mut ps as *mut CUdeviceptr).cast(),
        (&mut psc as *mut CUdeviceptr).cast(),
        (&mut pd as *mut CUdeviceptr).cast(),
        (&mut t_u32 as *mut u32).cast(),
        (&mut h_u32 as *mut u32).cast(),
    ];
    // SAFETY: Valid `[tokens, hidden]` and `[tokens]` BF16 buffers on device.
    unsafe {
        func.launch(
            [grid_1d(total, block()), 1, 1],
            [block(), 1, 1],
            0,
            stream,
            &mut params,
        )
    }?;
    Ok(())
}

/// Evaluates Inkling 2 Block Attention Residual depth softmax across `[n_blocks, tokens, hidden]` BF16.
#[allow(clippy::too_many_arguments)]
pub fn block_residual_mix_bf16(
    cache: &KernelCache,
    ctx: &CudaContext,
    stream: &CudaStream,
    blocks_bf16: CUdeviceptr,
    query_f32: CUdeviceptr,
    out_bf16: CUdeviceptr,
    tokens: usize,
    n_blocks: usize,
    hidden: usize,
    eps: f32,
) -> OpsResult<()> {
    if tokens == 0 || n_blocks == 0 || n_blocks > 64 || hidden == 0 {
        return Err(OpsError::InvalidShape(format!(
            "block_residual_mix_bf16 invalid args: tokens={tokens} n_blocks={n_blocks} hidden={hidden}"
        )));
    }
    let (mut t_u32, mut b_u32, mut h_u32, mut e_val) =
        (tokens as u32, n_blocks as u32, hidden as u32, eps);
    let module = cache.get_or_compile(ctx, MOD_NAME, KERNEL_SRC)?;
    let func = module.function("block_residual_mix_bf16_kernel")?;
    let (mut pb, mut pq, mut po) = (blocks_bf16, query_f32, out_bf16);
    let mut params: [*mut c_void; 7] = [
        (&mut pb as *mut CUdeviceptr).cast(),
        (&mut pq as *mut CUdeviceptr).cast(),
        (&mut po as *mut CUdeviceptr).cast(),
        (&mut t_u32 as *mut u32).cast(),
        (&mut b_u32 as *mut u32).cast(),
        (&mut h_u32 as *mut u32).cast(),
        (&mut e_val as *mut f32).cast(),
    ];
    // SAFETY: Valid `[n_blocks, tokens, hidden]` BF16 and `[hidden]` FP32 buffers.
    unsafe { func.launch([t_u32, 1, 1], [block(), 1, 1], 0, stream, &mut params) }?;
    Ok(())
}
