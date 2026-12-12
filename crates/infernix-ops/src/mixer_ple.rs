//! Host dispatch wrappers for Per-Layer Embedding (PLE) FP8 decode,
//! stream-wise dot gating, and causal depthwise conv1d residual injection.

use std::ffi::c_void;

use infernix_core::cuda::{CUdeviceptr, CudaContext, CudaStream};

use crate::error::{OpsError, OpsResult};
use crate::kernel_cache::{KernelCache, grid_1d};
use crate::linear_tc::to_u32;
use crate::mixer_proj::{KERNEL_SRC, MOD_NAME, align_up_256, block, checked_bf16_bytes};

/// Decodes FP8 E4M3FN PLE n-gram rows `rows_u8[tokens, heads, width]` with scalar BF16 `scale`
/// into `out_bf16[tokens, heads * width]`.
pub fn ple_embed_fp8(
    cache: &KernelCache,
    ctx: &CudaContext,
    stream: &CudaStream,
    rows_u8: CUdeviceptr,
    scale_bf16: CUdeviceptr,
    out_bf16: CUdeviceptr,
    total_elems: usize,
) -> OpsResult<()> {
    if total_elems == 0 {
        return Err(OpsError::InvalidShape(
            "ple_embed_fp8 requires total_elems > 0".into(),
        ));
    }
    let mut tot_u64 = total_elems as u64;
    let module = cache.get_or_compile(ctx, MOD_NAME, KERNEL_SRC)?;
    let func = module.function("ple_embed_fp8_kernel")?;
    let (mut pr, mut ps, mut po) = (rows_u8, scale_bf16, out_bf16);
    let mut params: [*mut c_void; 4] = [
        (&mut pr as *mut CUdeviceptr).cast(),
        (&mut ps as *mut CUdeviceptr).cast(),
        (&mut po as *mut CUdeviceptr).cast(),
        (&mut tot_u64 as *mut u64).cast(),
    ];
    // SAFETY: Valid `total_elems` FP8 bytes and BF16 output.
    unsafe {
        func.launch(
            [grid_1d(total_elems, block()), 1, 1],
            [block(), 1, 1],
            0,
            stream,
            &mut params,
        )
    }?;
    Ok(())
}

/// Scratch bytes required by [`ple_project`].
pub fn ple_project_scratch_bytes(tokens: usize, streams: usize, hidden: usize) -> OpsResult<usize> {
    let total = tokens
        .checked_mul(streams)
        .and_then(|v| v.checked_mul(hidden))
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(|| OpsError::InvalidShape("ple_project scratch overflow".into()))?;
    let half = align_up_256(total)?;
    half.checked_mul(2)
        .ok_or_else(|| OpsError::InvalidShape("ple_project scratch total overflow".into()))
}

/// Per-layer embedding (PLE) gating, norm, and causal depthwise conv1d injection into
/// hyper-connection residual streams `residual_inout[tokens, streams * hidden]`.
#[allow(clippy::too_many_arguments)]
pub fn ple_project(
    cache: &KernelCache,
    ctx: &CudaContext,
    stream: &CudaStream,
    key_bf16: CUdeviceptr,
    value_bf16: CUdeviceptr,
    residual_inout: CUdeviceptr,
    key_norm_bf16: CUdeviceptr,
    query_norm_bf16: CUdeviceptr,
    conv_norm_bf16: CUdeviceptr,
    conv_weight_bf16: CUdeviceptr,
    scratch: CUdeviceptr,
    tokens: usize,
    streams: usize,
    hidden: usize,
    kernel_size: usize,
    dilation: usize,
    eps: f32,
) -> OpsResult<()> {
    if tokens == 0 || streams == 0 || hidden == 0 || kernel_size == 0 || dilation == 0 {
        return Err(OpsError::InvalidShape(
            "ple_project requires positive dimensions".into(),
        ));
    }
    let channels = streams
        .checked_mul(hidden)
        .ok_or_else(|| OpsError::InvalidShape("ple_project streams*hidden overflow".into()))?;
    let total_elems = tokens
        .checked_mul(channels)
        .ok_or_else(|| OpsError::InvalidShape("ple_project tokens*channels overflow".into()))?;
    let half_bytes = align_up_256(checked_bf16_bytes(tokens, channels, "ple_project")?)?;
    let gated_ptr = scratch;
    let norm_ptr = scratch + half_bytes as u64;

    let module = cache.get_or_compile(ctx, MOD_NAME, KERNEL_SRC)?;
    let gate_fn = module.function("ple_gate_kernel")?;
    let (mut pk, mut pv, mut pr, mut pkn, mut pqn, mut pcn, mut pg, mut pn) = (
        key_bf16,
        value_bf16,
        residual_inout,
        key_norm_bf16,
        query_norm_bf16,
        conv_norm_bf16,
        gated_ptr,
        norm_ptr,
    );
    let (mut t_u32, mut s_u32, mut h_u32, mut eps_f) = (
        to_u32(tokens, "tokens")?,
        to_u32(streams, "streams")?,
        to_u32(hidden, "hidden")?,
        eps,
    );
    let gate_grid_x = to_u32(
        tokens
            .checked_mul(streams)
            .ok_or_else(|| OpsError::InvalidShape("ple gate grid overflow".into()))?,
        "ple gate grid",
    )?;
    let mut gate_params: [*mut c_void; 12] = [
        (&mut pk as *mut CUdeviceptr).cast(),
        (&mut pv as *mut CUdeviceptr).cast(),
        (&mut pr as *mut CUdeviceptr).cast(),
        (&mut pkn as *mut CUdeviceptr).cast(),
        (&mut pqn as *mut CUdeviceptr).cast(),
        (&mut pcn as *mut CUdeviceptr).cast(),
        (&mut pg as *mut CUdeviceptr).cast(),
        (&mut pn as *mut CUdeviceptr).cast(),
        (&mut t_u32 as *mut u32).cast(),
        (&mut s_u32 as *mut u32).cast(),
        (&mut h_u32 as *mut u32).cast(),
        (&mut eps_f as *mut f32).cast(),
    ];
    // SAFETY: Caller supplies valid `[tokens, streams * hidden]` / `[tokens, hidden]` BF16 buffers.
    unsafe {
        gate_fn.launch(
            [gate_grid_x, 1, 1],
            [block(), 1, 1],
            0,
            stream,
            &mut gate_params,
        )
    }?;

    let conv_fn = module.function("ple_conv_inject_kernel")?;
    let (mut pcw, mut c_u32, mut ks_u32, mut dil_u32) = (
        conv_weight_bf16,
        to_u32(channels, "channels")?,
        to_u32(kernel_size, "kernel_size")?,
        to_u32(dilation, "dilation")?,
    );
    let mut conv_params: [*mut c_void; 8] = [
        (&mut pg as *mut CUdeviceptr).cast(),
        (&mut pn as *mut CUdeviceptr).cast(),
        (&mut pcw as *mut CUdeviceptr).cast(),
        (&mut pr as *mut CUdeviceptr).cast(),
        (&mut t_u32 as *mut u32).cast(),
        (&mut c_u32 as *mut u32).cast(),
        (&mut ks_u32 as *mut u32).cast(),
        (&mut dil_u32 as *mut u32).cast(),
    ];
    // SAFETY: Valid `[tokens, channels]` gated/norm/residual and `[kernel_size, channels]` conv_weight.
    unsafe {
        conv_fn.launch(
            [grid_1d(total_elems, block()), 1, 1],
            [block(), 1, 1],
            0,
            stream,
            &mut conv_params,
        )
    }?;
    Ok(())
}
