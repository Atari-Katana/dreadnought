//! Host dispatch wrappers for RMSNorm, LayerNorm, RoPE 1D, and MRoPE 3D GPU ops.

use std::ffi::c_void;

use infernix_core::cuda::{CUdeviceptr, CudaContext, CudaStream};
use infernix_core::tuning::with_active_tuning;

use crate::error::{OpsError, OpsResult};
use crate::kernel_cache::{KernelCache, grid_1d};

const KERNEL_SRC: &str = include_str!("../kernels/norm_rope.cu");
const MOD_NAME: &str = "norm_rope.cu";

fn block() -> u32 {
    with_active_tuning(|t| t.ops.norm_rope_block_threads)
}

/// RMSNorm epilogue variant matching `ops/kernel/rmsnorm.cuh`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum RmsEpilogue {
    /// `x * inv_rms * weight`
    Plain = 0,
    /// `x * inv_rms * (weight + 1.0)` (Qwen3.5/Qwen4 norm convention)
    Offset = 1,
    /// `x * inv_rms * weight * silu(z)`
    Gated = 2,
    /// `x * inv_rms * weight * sigmoid(z)`
    SigmoidGated = 3,
}

/// Applies RMSNorm across `[rows, dim]` BF16 rows with optional gating tensor `z`.
#[allow(clippy::too_many_arguments)]
pub fn rmsnorm_bf16(
    cache: &KernelCache,
    ctx: &CudaContext,
    stream: &CudaStream,
    x: CUdeviceptr,
    weight: CUdeviceptr,
    z: Option<CUdeviceptr>,
    out: CUdeviceptr,
    rows: usize,
    dim: usize,
    eps: f32,
    epilogue: RmsEpilogue,
) -> OpsResult<()> {
    if rows == 0 || dim == 0 {
        return Err(OpsError::InvalidShape(
            "rmsnorm_bf16: zero dimension".into(),
        ));
    }
    if matches!(epilogue, RmsEpilogue::Gated | RmsEpilogue::SigmoidGated) && z.is_none() {
        return Err(OpsError::InvalidShape(
            "rmsnorm_bf16: gated epilogue requires z tensor".into(),
        ));
    }
    let mut r_u64 = rows as u64;
    let mut d_u32 = u32::try_from(dim)
        .map_err(|_| OpsError::InvalidShape("rmsnorm_bf16 dim overflows u32".into()))?;
    let mut eps_val = eps;
    let mut epi_val = epilogue as i32;
    let grid_x = u32::try_from(rows)
        .map_err(|_| OpsError::InvalidShape("rmsnorm_bf16 rows overflows u32 grid".into()))?;

    let module = cache.get_or_compile(ctx, MOD_NAME, KERNEL_SRC)?;
    let func = module.function("rmsnorm_bf16_kernel")?;
    let (mut px, mut pw, mut pz, mut po) = (x, weight, z.unwrap_or(0), out);
    let mut params: [*mut c_void; 8] = [
        (&mut px as *mut CUdeviceptr).cast(),
        (&mut pw as *mut CUdeviceptr).cast(),
        (&mut pz as *mut CUdeviceptr).cast(),
        (&mut po as *mut CUdeviceptr).cast(),
        (&mut r_u64 as *mut u64).cast(),
        (&mut d_u32 as *mut u32).cast(),
        (&mut eps_val as *mut f32).cast(),
        (&mut epi_val as *mut i32).cast(),
    ];
    // SAFETY: Caller ensures `[rows, dim]` BF16 inputs and `[dim]` weight on device.
    unsafe { func.launch([grid_x, 1, 1], [block(), 1, 1], 0, stream, &mut params) }?;
    Ok(())
}

/// Applies RMSNorm reading `[rows, dim]` FP32 input `x` and writing BF16 `out` with optional gating `z`.
#[allow(clippy::too_many_arguments)]
pub fn rmsnorm_f32_to_bf16(
    cache: &KernelCache,
    ctx: &CudaContext,
    stream: &CudaStream,
    x_f32: CUdeviceptr,
    weight: CUdeviceptr,
    z: Option<CUdeviceptr>,
    out_bf16: CUdeviceptr,
    rows: usize,
    dim: usize,
    eps: f32,
    epilogue: RmsEpilogue,
) -> OpsResult<()> {
    if rows == 0 || dim == 0 {
        return Err(OpsError::InvalidShape(
            "rmsnorm_f32_to_bf16: zero dimension".into(),
        ));
    }
    if matches!(epilogue, RmsEpilogue::Gated | RmsEpilogue::SigmoidGated) && z.is_none() {
        return Err(OpsError::InvalidShape(
            "rmsnorm_f32_to_bf16: gated epilogue requires z tensor".into(),
        ));
    }
    let mut r_u64 = rows as u64;
    let mut d_u32 = u32::try_from(dim)
        .map_err(|_| OpsError::InvalidShape("rmsnorm_f32_to_bf16 dim overflows u32".into()))?;
    let mut eps_val = eps;
    let mut epi_val = epilogue as i32;
    let grid_x = u32::try_from(rows).map_err(|_| {
        OpsError::InvalidShape("rmsnorm_f32_to_bf16 rows overflows u32 grid".into())
    })?;

    let module = cache.get_or_compile(ctx, MOD_NAME, KERNEL_SRC)?;
    let func = module.function("rmsnorm_f32_in_bf16_kernel")?;
    let (mut px, mut pw, mut pz, mut po) = (x_f32, weight, z.unwrap_or(0), out_bf16);
    let mut params: [*mut c_void; 8] = [
        (&mut px as *mut CUdeviceptr).cast(),
        (&mut pw as *mut CUdeviceptr).cast(),
        (&mut pz as *mut CUdeviceptr).cast(),
        (&mut po as *mut CUdeviceptr).cast(),
        (&mut r_u64 as *mut u64).cast(),
        (&mut d_u32 as *mut u32).cast(),
        (&mut eps_val as *mut f32).cast(),
        (&mut epi_val as *mut i32).cast(),
    ];
    // SAFETY: Caller ensures `[rows, dim]` FP32 input, `[dim]` BF16 weight, and `[rows, dim]` BF16 output.
    unsafe { func.launch([grid_x, 1, 1], [block(), 1, 1], 0, stream, &mut params) }?;
    Ok(())
}

/// Applies full mean+variance LayerNorm across `[rows, dim]` BF16 rows.
#[allow(clippy::too_many_arguments)]
pub fn layer_norm_bf16(
    cache: &KernelCache,
    ctx: &CudaContext,
    stream: &CudaStream,
    x: CUdeviceptr,
    weight: CUdeviceptr,
    bias: Option<CUdeviceptr>,
    out: CUdeviceptr,
    rows: usize,
    dim: usize,
    eps: f32,
) -> OpsResult<()> {
    if rows == 0 || dim == 0 {
        return Err(OpsError::InvalidShape(
            "layer_norm_bf16: zero dimension".into(),
        ));
    }
    let mut r_u64 = rows as u64;
    let mut d_u32 = u32::try_from(dim)
        .map_err(|_| OpsError::InvalidShape("layer_norm_bf16 dim overflows u32".into()))?;
    let mut eps_val = eps;
    let grid_x = u32::try_from(rows)
        .map_err(|_| OpsError::InvalidShape("layer_norm_bf16 rows overflows u32 grid".into()))?;

    let module = cache.get_or_compile(ctx, MOD_NAME, KERNEL_SRC)?;
    let func = module.function("layer_norm_bf16_kernel")?;
    let (mut px, mut pw, mut pb, mut po) = (x, weight, bias.unwrap_or(0), out);
    let mut params: [*mut c_void; 7] = [
        (&mut px as *mut CUdeviceptr).cast(),
        (&mut pw as *mut CUdeviceptr).cast(),
        (&mut pb as *mut CUdeviceptr).cast(),
        (&mut po as *mut CUdeviceptr).cast(),
        (&mut r_u64 as *mut u64).cast(),
        (&mut d_u32 as *mut u32).cast(),
        (&mut eps_val as *mut f32).cast(),
    ];
    // SAFETY: Caller supplies `[rows, dim]` BF16 inputs, `[dim]` weight, and optional `[dim]` bias.
    unsafe { func.launch([grid_x, 1, 1], [block(), 1, 1], 0, stream, &mut params) }?;
    Ok(())
}

fn validate_rope_dims(
    tokens: usize,
    q_heads: usize,
    k_heads: usize,
    k_ptr: Option<CUdeviceptr>,
    head_dim: usize,
    rotary_dim: usize,
) -> OpsResult<()> {
    if tokens == 0 || q_heads == 0 || head_dim == 0 || rotary_dim == 0 {
        return Err(OpsError::InvalidShape(
            "RoPE dimension must be positive".into(),
        ));
    }
    if k_ptr.is_none() && k_heads != 0 {
        return Err(OpsError::InvalidShape(
            "RoPE k_heads must be 0 when k is None".into(),
        ));
    }
    if !rotary_dim.is_multiple_of(2) || rotary_dim > head_dim {
        return Err(OpsError::InvalidShape(format!(
            "rotary_dim={rotary_dim} must be even and <= head_dim={head_dim}"
        )));
    }
    Ok(())
}

/// Applies 1D NeoX half-split rotary embeddings in-place to `q` and optional `k`.
#[allow(clippy::too_many_arguments)]
pub fn rope_1d_bf16(
    cache: &KernelCache,
    ctx: &CudaContext,
    stream: &CudaStream,
    positions_i32: CUdeviceptr,
    q: CUdeviceptr,
    k: Option<CUdeviceptr>,
    tokens: usize,
    q_heads: usize,
    k_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    theta: f32,
) -> OpsResult<()> {
    validate_rope_dims(tokens, q_heads, k_heads, k, head_dim, rotary_dim)?;
    let total_pairs = tokens * (rotary_dim / 2);
    let mut t_u32 = tokens as u32;
    let mut qh_u32 = q_heads as u32;
    let mut kh_u32 = k_heads as u32;
    let mut hd_u32 = head_dim as u32;
    let mut rd_u32 = rotary_dim as u32;
    let mut th = theta;

    let module = cache.get_or_compile(ctx, MOD_NAME, KERNEL_SRC)?;
    let func = module.function("rope_1d_bf16_kernel")?;
    let (mut pp, mut pq, mut pk) = (positions_i32, q, k.unwrap_or(0));
    let mut params: [*mut c_void; 9] = [
        (&mut pp as *mut CUdeviceptr).cast(),
        (&mut pq as *mut CUdeviceptr).cast(),
        (&mut pk as *mut CUdeviceptr).cast(),
        (&mut t_u32 as *mut u32).cast(),
        (&mut qh_u32 as *mut u32).cast(),
        (&mut kh_u32 as *mut u32).cast(),
        (&mut hd_u32 as *mut u32).cast(),
        (&mut rd_u32 as *mut u32).cast(),
        (&mut th as *mut f32).cast(),
    ];
    // SAFETY: Caller supplies `[tokens]` i32 positions and `[tokens, heads, head_dim]` BF16 q/k.
    unsafe {
        func.launch(
            [grid_1d(total_pairs, block()), 1, 1],
            [block(), 1, 1],
            0,
            stream,
            &mut params,
        )
    }?;
    Ok(())
}

/// Applies 3D multimodal MRoPE in-place (`positions_3xt` shaped `[3, tokens]` i32).
#[allow(clippy::too_many_arguments)]
pub fn mrope_3d_bf16(
    cache: &KernelCache,
    ctx: &CudaContext,
    stream: &CudaStream,
    positions_3xt_i32: CUdeviceptr,
    q: CUdeviceptr,
    k: Option<CUdeviceptr>,
    tokens: usize,
    q_heads: usize,
    k_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    theta: f32,
    interleaved: bool,
    sections: [u32; 3],
) -> OpsResult<()> {
    validate_rope_dims(tokens, q_heads, k_heads, k, head_dim, rotary_dim)?;
    let half = (rotary_dim / 2) as u32;
    if sections.iter().sum::<u32>() != half {
        return Err(OpsError::InvalidShape(format!(
            "MRoPE sections {sections:?} must sum to rotary_dim/2={half}"
        )));
    }
    let total_pairs = tokens * (half as usize);
    let mut t_u32 = tokens as u32;
    let mut qh_u32 = q_heads as u32;
    let mut kh_u32 = k_heads as u32;
    let mut hd_u32 = head_dim as u32;
    let mut rd_u32 = rotary_dim as u32;
    let mut th = theta;
    let mut il_i32 = i32::from(interleaved);
    let (mut s0, mut s1, mut s2) = (sections[0], sections[1], sections[2]);

    let module = cache.get_or_compile(ctx, MOD_NAME, KERNEL_SRC)?;
    let func = module.function("mrope_3d_bf16_kernel")?;
    let (mut pp, mut pq, mut pk) = (positions_3xt_i32, q, k.unwrap_or(0));
    let mut params: [*mut c_void; 13] = [
        (&mut pp as *mut CUdeviceptr).cast(),
        (&mut pq as *mut CUdeviceptr).cast(),
        (&mut pk as *mut CUdeviceptr).cast(),
        (&mut t_u32 as *mut u32).cast(),
        (&mut qh_u32 as *mut u32).cast(),
        (&mut kh_u32 as *mut u32).cast(),
        (&mut hd_u32 as *mut u32).cast(),
        (&mut rd_u32 as *mut u32).cast(),
        (&mut th as *mut f32).cast(),
        (&mut il_i32 as *mut i32).cast(),
        (&mut s0 as *mut u32).cast(),
        (&mut s1 as *mut u32).cast(),
        (&mut s2 as *mut u32).cast(),
    ];
    // SAFETY: Caller ensures `[3, tokens]` i32 positions and `[tokens, heads, head_dim]` BF16 q/k.
    unsafe {
        func.launch(
            [grid_1d(total_pairs, block()), 1, 1],
            [block(), 1, 1],
            0,
            stream,
            &mut params,
        )
    }?;
    Ok(())
}
