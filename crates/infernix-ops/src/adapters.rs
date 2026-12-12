//! Host dispatch wrappers for LoRA addend, Ablate direction cut, softcap,
//! 2D slice/scatter, and grouped-head repeat+scale CUDA kernels.

use std::ffi::c_void;

use infernix_core::cuda::{CUdeviceptr, CudaContext, CudaStream};
use infernix_core::tuning::active_tuning;

use crate::error::{OpsError, OpsResult};
use crate::kernel_cache::{KernelCache, grid_1d};

const KERNEL_SRC: &str = include_str!("../kernels/adapters.cu");
const MOD_NAME: &str = "adapters.cu";

fn block() -> u32 {
    active_tuning().ops.adapters_block_threads
}

/// Subtracts `alpha * dot(x[t], u) * u` in-place per token row (`x` BF16 `[tokens, hidden]`, `u` FP32 `[hidden]`).
#[allow(clippy::too_many_arguments)]
pub fn direction_cut_bf16(
    cache: &KernelCache,
    ctx: &CudaContext,
    stream: &CudaStream,
    x_inout: CUdeviceptr,
    unit_dir_f32: CUdeviceptr,
    tokens: usize,
    hidden: usize,
    alpha: f32,
) -> OpsResult<()> {
    if tokens == 0 || hidden == 0 {
        return Err(OpsError::InvalidShape(
            "direction_cut_bf16: zero dimension".into(),
        ));
    }
    let mut t_u32 = u32::try_from(tokens)
        .map_err(|_| OpsError::InvalidShape("direction_cut tokens overflows u32".into()))?;
    let mut h_u32 = u32::try_from(hidden)
        .map_err(|_| OpsError::InvalidShape("direction_cut hidden overflows u32".into()))?;
    let mut a_val = alpha;

    let module = cache.get_or_compile(ctx, MOD_NAME, KERNEL_SRC)?;
    let func = module.function("direction_cut_bf16_kernel")?;
    let (mut px, mut pu) = (x_inout, unit_dir_f32);
    let mut params: [*mut c_void; 5] = [
        (&mut px as *mut CUdeviceptr).cast(),
        (&mut pu as *mut CUdeviceptr).cast(),
        (&mut t_u32 as *mut u32).cast(),
        (&mut h_u32 as *mut u32).cast(),
        (&mut a_val as *mut f32).cast(),
    ];
    // SAFETY: Valid `[tokens, hidden]` BF16 and `[hidden]` FP32 buffers.
    unsafe { func.launch([t_u32, 1, 1], [block(), 1, 1], 0, stream, &mut params) }?;
    Ok(())
}

/// Accumulates `out[t, o] += scale * sum_r u[t, r] * b[o, r]` in-place.
#[allow(clippy::too_many_arguments)]
pub fn lora_add_bf16(
    cache: &KernelCache,
    ctx: &CudaContext,
    stream: &CudaStream,
    u: CUdeviceptr,
    b: CUdeviceptr,
    out_inout: CUdeviceptr,
    tokens: usize,
    out_dim: usize,
    rank: usize,
    scale: f32,
) -> OpsResult<()> {
    if tokens == 0 || out_dim == 0 || rank == 0 {
        return Err(OpsError::InvalidShape(
            "lora_add_bf16: zero dimension".into(),
        ));
    }
    let total = tokens
        .checked_mul(out_dim)
        .ok_or_else(|| OpsError::InvalidShape("lora_add_bf16: element overflow".into()))?;
    let mut t_u32 = u32::try_from(tokens)
        .map_err(|_| OpsError::InvalidShape("lora_add tokens overflows u32".into()))?;
    let mut o_u32 = u32::try_from(out_dim)
        .map_err(|_| OpsError::InvalidShape("lora_add out_dim overflows u32".into()))?;
    let mut r_u32 = u32::try_from(rank)
        .map_err(|_| OpsError::InvalidShape("lora_add rank overflows u32".into()))?;
    let mut sc = scale;

    let module = cache.get_or_compile(ctx, MOD_NAME, KERNEL_SRC)?;
    let func = module.function("lora_add_bf16_kernel")?;
    let (mut pu, mut pb, mut po) = (u, b, out_inout);
    let mut params: [*mut c_void; 7] = [
        (&mut pu as *mut CUdeviceptr).cast(),
        (&mut pb as *mut CUdeviceptr).cast(),
        (&mut po as *mut CUdeviceptr).cast(),
        (&mut t_u32 as *mut u32).cast(),
        (&mut o_u32 as *mut u32).cast(),
        (&mut r_u32 as *mut u32).cast(),
        (&mut sc as *mut f32).cast(),
    ];
    // SAFETY: Valid BF16 `[tokens, rank]`, `[out_dim, rank]`, and `[tokens, out_dim]` buffers.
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

/// Applies `out[i] = cap * tanh(x[i] / cap)` across `n` BF16 elements (`cap > 0`).
#[allow(clippy::too_many_arguments)]
pub fn tanh_softcap_bf16(
    cache: &KernelCache,
    ctx: &CudaContext,
    stream: &CudaStream,
    x: CUdeviceptr,
    out: CUdeviceptr,
    n: usize,
    cap: f32,
) -> OpsResult<()> {
    if n == 0 || !cap.is_finite() || cap <= 0.0 {
        return Err(OpsError::InvalidShape(
            "tanh_softcap_bf16 requires n > 0 and positive finite cap".into(),
        ));
    }
    let mut n_u64 = n as u64;
    let mut c_val = cap;
    let module = cache.get_or_compile(ctx, MOD_NAME, KERNEL_SRC)?;
    let func = module.function("tanh_softcap_bf16_kernel")?;
    let (mut px, mut po) = (x, out);
    let mut params: [*mut c_void; 4] = [
        (&mut px as *mut CUdeviceptr).cast(),
        (&mut po as *mut CUdeviceptr).cast(),
        (&mut n_u64 as *mut u64).cast(),
        (&mut c_val as *mut f32).cast(),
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

/// Applies `out[i] = cap * tanh(x[i] / cap)` across `n` FP32 elements (`cap > 0`).
#[allow(clippy::too_many_arguments)]
pub fn tanh_softcap_f32(
    cache: &KernelCache,
    ctx: &CudaContext,
    stream: &CudaStream,
    x: CUdeviceptr,
    out: CUdeviceptr,
    n: usize,
    cap: f32,
) -> OpsResult<()> {
    if n == 0 || !cap.is_finite() || cap <= 0.0 {
        return Err(OpsError::InvalidShape(
            "tanh_softcap_f32 requires n > 0 and positive finite cap".into(),
        ));
    }
    let mut n_u64 = n as u64;
    let mut c_val = cap;
    let module = cache.get_or_compile(ctx, MOD_NAME, KERNEL_SRC)?;
    let func = module.function("tanh_softcap_f32_kernel")?;
    let (mut px, mut po) = (x, out);
    let mut params: [*mut c_void; 4] = [
        (&mut px as *mut CUdeviceptr).cast(),
        (&mut po as *mut CUdeviceptr).cast(),
        (&mut n_u64 as *mut u64).cast(),
        (&mut c_val as *mut f32).cast(),
    ];
    // SAFETY: Valid `n`-element FP32 buffers on device.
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

/// Copies `dst[r, c] = src[r, col_offset + c]` over `[rows, dst_cols]` BF16 elements.
#[allow(clippy::too_many_arguments)]
pub fn slice_2d_bf16(
    cache: &KernelCache,
    ctx: &CudaContext,
    stream: &CudaStream,
    src: CUdeviceptr,
    dst: CUdeviceptr,
    rows: usize,
    src_cols: usize,
    dst_cols: usize,
    col_offset: usize,
) -> OpsResult<()> {
    if rows == 0 || dst_cols == 0 || col_offset.saturating_add(dst_cols) > src_cols {
        return Err(OpsError::InvalidShape(
            "slice_2d_bf16 invalid bounds".into(),
        ));
    }
    let total = rows
        .checked_mul(dst_cols)
        .ok_or_else(|| OpsError::InvalidShape("slice_2d_bf16 overflow".into()))?;
    let (mut r_u32, mut sc_u32, mut dc_u32, mut co_u32) = (
        rows as u32,
        src_cols as u32,
        dst_cols as u32,
        col_offset as u32,
    );
    let module = cache.get_or_compile(ctx, MOD_NAME, KERNEL_SRC)?;
    let func = module.function("slice_2d_bf16_kernel")?;
    let (mut ps, mut pd) = (src, dst);
    let mut params: [*mut c_void; 6] = [
        (&mut ps as *mut CUdeviceptr).cast(),
        (&mut pd as *mut CUdeviceptr).cast(),
        (&mut r_u32 as *mut u32).cast(),
        (&mut sc_u32 as *mut u32).cast(),
        (&mut dc_u32 as *mut u32).cast(),
        (&mut co_u32 as *mut u32).cast(),
    ];
    // SAFETY: Valid `[rows, src_cols]` and `[rows, dst_cols]` BF16 buffers.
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

/// Copies `dst[r, col_offset + c] = src[r, c]` over `[rows, src_cols]` BF16 elements.
#[allow(clippy::too_many_arguments)]
pub fn scatter_2d_bf16(
    cache: &KernelCache,
    ctx: &CudaContext,
    stream: &CudaStream,
    src: CUdeviceptr,
    dst: CUdeviceptr,
    rows: usize,
    src_cols: usize,
    dst_cols: usize,
    col_offset: usize,
) -> OpsResult<()> {
    if rows == 0 || src_cols == 0 || col_offset.saturating_add(src_cols) > dst_cols {
        return Err(OpsError::InvalidShape(
            "scatter_2d_bf16 invalid bounds".into(),
        ));
    }
    let total = rows
        .checked_mul(src_cols)
        .ok_or_else(|| OpsError::InvalidShape("scatter_2d_bf16 overflow".into()))?;
    let (mut r_u32, mut sc_u32, mut dc_u32, mut co_u32) = (
        rows as u32,
        src_cols as u32,
        dst_cols as u32,
        col_offset as u32,
    );
    let module = cache.get_or_compile(ctx, MOD_NAME, KERNEL_SRC)?;
    let func = module.function("scatter_2d_bf16_kernel")?;
    let (mut ps, mut pd) = (src, dst);
    let mut params: [*mut c_void; 6] = [
        (&mut ps as *mut CUdeviceptr).cast(),
        (&mut pd as *mut CUdeviceptr).cast(),
        (&mut r_u32 as *mut u32).cast(),
        (&mut sc_u32 as *mut u32).cast(),
        (&mut dc_u32 as *mut u32).cast(),
        (&mut co_u32 as *mut u32).cast(),
    ];
    // SAFETY: Valid `[rows, src_cols]` and `[rows, dst_cols]` BF16 buffers.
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

/// Expands `src[tokens, src_heads, head_dim]` to `dst[tokens, dst_heads, head_dim]` and scales by `scale`.
#[allow(clippy::too_many_arguments)]
pub fn repeat_heads_scale_bf16(
    cache: &KernelCache,
    ctx: &CudaContext,
    stream: &CudaStream,
    src: CUdeviceptr,
    dst: CUdeviceptr,
    tokens: usize,
    src_heads: usize,
    dst_heads: usize,
    head_dim: usize,
    scale: f32,
) -> OpsResult<()> {
    if tokens == 0
        || src_heads == 0
        || dst_heads == 0
        || head_dim == 0
        || !dst_heads.is_multiple_of(src_heads)
    {
        return Err(OpsError::InvalidShape(
            "repeat_heads_scale_bf16 invalid grouped head geometry".into(),
        ));
    }
    let total = tokens
        .checked_mul(dst_heads)
        .and_then(|v| v.checked_mul(head_dim))
        .ok_or_else(|| OpsError::InvalidShape("repeat_heads_scale_bf16 overflow".into()))?;
    let (mut t_u32, mut sh_u32, mut dh_u32, mut hd_u32, mut sc) = (
        tokens as u32,
        src_heads as u32,
        dst_heads as u32,
        head_dim as u32,
        scale,
    );
    let module = cache.get_or_compile(ctx, MOD_NAME, KERNEL_SRC)?;
    let func = module.function("repeat_heads_scale_bf16_kernel")?;
    let (mut ps, mut pd) = (src, dst);
    let mut params: [*mut c_void; 7] = [
        (&mut ps as *mut CUdeviceptr).cast(),
        (&mut pd as *mut CUdeviceptr).cast(),
        (&mut t_u32 as *mut u32).cast(),
        (&mut sh_u32 as *mut u32).cast(),
        (&mut dh_u32 as *mut u32).cast(),
        (&mut hd_u32 as *mut u32).cast(),
        (&mut sc as *mut f32).cast(),
    ];
    // SAFETY: Valid grouped-head BF16 buffers on device.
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
