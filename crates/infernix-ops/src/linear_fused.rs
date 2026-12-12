//! Fused linear epilogue dispatchers (`linear_add`, `linear_pair`, `linear_swiglu`).

use std::ffi::c_void;

use infernix_core::cuda::{CUdeviceptr, CudaContext, CudaStream};
use infernix_core::tuning::with_active_tuning;
use infernix_core::weight::{QType, QuantLayout, WeightGeometry};

use crate::error::{OpsError, OpsResult};
use crate::kernel_cache::KernelCache;
use crate::linear::LinearOutDType;
use crate::linear_tc::{
    extract_quant_params, linear_bf16_gemv_vec4, linear_quant_tiled_tc, to_u32, to_usize,
    warp_grid_x,
};

const FUSED_SRC: &str = concat!(
    include_str!("../kernels/quant_dot.cuh"),
    "\n",
    include_str!("../kernels/quant_dot_nvfp4.cuh"),
    "\n",
    include_str!("../kernels/linear_fused.cu")
);
const FUSED_MOD: &str = "linear_fused.cu";

/// Fused residual linear update: `residual_inout[M, N] += X[M, K] @ W[N, K]^T`.
#[allow(clippy::too_many_arguments)]
pub fn linear_add(
    cache: &KernelCache,
    ctx: &CudaContext,
    stream: &CudaStream,
    x_bf16: CUdeviceptr,
    weight_ptr: CUdeviceptr,
    geom: &WeightGeometry,
    m_rows: usize,
    residual_inout: CUdeviceptr,
    out_dtype: LinearOutDType,
) -> OpsResult<()> {
    if m_rows == 0 {
        return Err(OpsError::InvalidShape(
            "linear_add requires m_rows > 0".into(),
        ));
    }
    let mut qp = extract_quant_params(geom)?;
    let n = to_usize(geom.shape[0], "linear_add N")?;
    let k = to_usize(geom.shape[1], "linear_add K")?;
    let (gemv_vec4_max_m, tiled_min_m, quant_tc_bm, warp_threads) = with_active_tuning(|t| {
        (
            t.ops.gemv_vec4_max_m,
            t.ops.tiled_min_m,
            t.ops.quant_tc_bm,
            t.ops.linear_fused_warp_threads,
        )
    });
    if geom.layout == QuantLayout::Contiguous
        && geom.format == QType::Bf16
        && m_rows <= gemv_vec4_max_m
        && m_rows < tiled_min_m
        && k.is_multiple_of(8)
        && (x_bf16 & 15) == 0
        && (weight_ptr & 15) == 0
    {
        return linear_bf16_gemv_vec4(
            cache,
            ctx,
            stream,
            x_bf16,
            weight_ptr,
            m_rows,
            n,
            k,
            residual_inout,
            true,
            out_dtype,
        );
    }
    if m_rows >= tiled_min_m
        && ctx.info().cc_major >= 8
        && m_rows.div_ceil(quant_tc_bm as usize) <= usize::from(u16::MAX)
    {
        return linear_quant_tiled_tc(
            cache,
            ctx,
            stream,
            x_bf16,
            weight_ptr,
            geom,
            m_rows,
            residual_inout,
            true,
            out_dtype,
        );
    }
    let (mut m_u32, mut n_u32, mut k_u32) = (
        to_u32(m_rows, "m_rows")?,
        to_u32(n, "n_rows")?,
        to_u32(k, "k_cols")?,
    );
    let mut out_f32 = i32::from(out_dtype == LinearOutDType::F32);
    let module = cache.get_or_compile(ctx, FUSED_MOD, FUSED_SRC)?;
    let (mut px, mut pw, mut pr) = (x_bf16, weight_ptr, residual_inout);
    if qp.quant_kind == 4 && m_rows <= 4 && n >= 2 && k.is_multiple_of(32) {
        let grid_x = warp_grid_x(m_rows, n.div_ceil(2), warp_threads)?;
        let func = module.function("linear_add_nvfp4_2row_kernel")?;
        let mut params: [*mut c_void; 10] = [
            (&mut px as *mut CUdeviceptr).cast(),
            (&mut pw as *mut CUdeviceptr).cast(),
            (&mut pr as *mut CUdeviceptr).cast(),
            (&mut m_u32 as *mut u32).cast(),
            (&mut n_u32 as *mut u32).cast(),
            (&mut k_u32 as *mut u32).cast(),
            (&mut qp.scale_offset as *mut u64).cast(),
            (&mut qp.coeff_offset as *mut u64).cast(),
            (&mut qp.flag_arg as *mut i32).cast(),
            (&mut out_f32 as *mut i32).cast(),
        ];
        // SAFETY: Caller provides valid `[m_rows, K]` input, NVFP4 weight payload, and `[m_rows, N]` residual.
        unsafe { func.launch([grid_x, 1, 1], [warp_threads, 1, 1], 0, stream, &mut params) }?;
        return Ok(());
    }
    let grid_x = warp_grid_x(m_rows, n, warp_threads)?;
    let func = module.function("linear_add_warp_kernel")?;
    let mut params: [*mut c_void; 17] = [
        (&mut px as *mut CUdeviceptr).cast(),
        (&mut pw as *mut CUdeviceptr).cast(),
        (&mut pr as *mut CUdeviceptr).cast(),
        (&mut m_u32 as *mut u32).cast(),
        (&mut n_u32 as *mut u32).cast(),
        (&mut k_u32 as *mut u32).cast(),
        (&mut qp.quant_kind as *mut u32).cast(),
        (&mut qp.bits as *mut u32).cast(),
        (&mut qp.group_size as *mut u32).cast(),
        (&mut qp.code_row_bytes as *mut u64).cast(),
        (&mut qp.high_offset as *mut u64).cast(),
        (&mut qp.high_row_bytes as *mut u64).cast(),
        (&mut qp.scale_offset as *mut u64).cast(),
        (&mut qp.scale_row_bytes as *mut u64).cast(),
        (&mut qp.coeff_offset as *mut u64).cast(),
        (&mut qp.flag_arg as *mut i32).cast(),
        (&mut out_f32 as *mut i32).cast(),
    ];
    // SAFETY: Caller provides valid `[m_rows, K]` input, weight payload, and `[m_rows, N]` residual.
    unsafe { func.launch([grid_x, 1, 1], [warp_threads, 1, 1], 0, stream, &mut params) }?;
    Ok(())
}

/// Paired same-shaped projections sharing input `x`:
/// `out1 = X @ W1^T`, `out2 = X @ W2^T`.
#[allow(clippy::too_many_arguments)]
pub fn linear_pair(
    cache: &KernelCache,
    ctx: &CudaContext,
    stream: &CudaStream,
    x_bf16: CUdeviceptr,
    w1_ptr: CUdeviceptr,
    geom1: &WeightGeometry,
    w2_ptr: CUdeviceptr,
    geom2: &WeightGeometry,
    m_rows: usize,
    out1: CUdeviceptr,
    out2: CUdeviceptr,
    out_dtype: LinearOutDType,
) -> OpsResult<()> {
    if m_rows == 0 {
        return Err(OpsError::InvalidShape(
            "linear_pair requires m_rows > 0".into(),
        ));
    }
    if geom1.format != geom2.format || geom1.layout != geom2.layout || geom1.shape != geom2.shape {
        return Err(OpsError::InvalidShape(format!(
            "linear_pair requires matching weight geometries, got {:?} vs {:?}",
            geom1.shape, geom2.shape
        )));
    }
    let mut qp = extract_quant_params(geom1)?;
    let n = to_usize(geom1.shape[0], "linear_pair N")?;
    let k = to_usize(geom1.shape[1], "linear_pair K")?;
    let warp_threads = with_active_tuning(|t| t.ops.linear_fused_warp_threads);
    let grid_x = warp_grid_x(m_rows, n, warp_threads)?;
    let (mut m_u32, mut n_u32, mut k_u32) = (
        to_u32(m_rows, "m_rows")?,
        to_u32(n, "n_rows")?,
        to_u32(k, "k_cols")?,
    );
    let mut out_f32 = i32::from(out_dtype == LinearOutDType::F32);
    let module = cache.get_or_compile(ctx, FUSED_MOD, FUSED_SRC)?;
    let func = module.function("linear_pair_warp_kernel")?;
    let (mut px, mut pw1, mut pw2, mut po1, mut po2) = (x_bf16, w1_ptr, w2_ptr, out1, out2);
    let mut params: [*mut c_void; 19] = [
        (&mut px as *mut CUdeviceptr).cast(),
        (&mut pw1 as *mut CUdeviceptr).cast(),
        (&mut pw2 as *mut CUdeviceptr).cast(),
        (&mut po1 as *mut CUdeviceptr).cast(),
        (&mut po2 as *mut CUdeviceptr).cast(),
        (&mut m_u32 as *mut u32).cast(),
        (&mut n_u32 as *mut u32).cast(),
        (&mut k_u32 as *mut u32).cast(),
        (&mut qp.quant_kind as *mut u32).cast(),
        (&mut qp.bits as *mut u32).cast(),
        (&mut qp.group_size as *mut u32).cast(),
        (&mut qp.code_row_bytes as *mut u64).cast(),
        (&mut qp.high_offset as *mut u64).cast(),
        (&mut qp.high_row_bytes as *mut u64).cast(),
        (&mut qp.scale_offset as *mut u64).cast(),
        (&mut qp.scale_row_bytes as *mut u64).cast(),
        (&mut qp.coeff_offset as *mut u64).cast(),
        (&mut qp.flag_arg as *mut i32).cast(),
        (&mut out_f32 as *mut i32).cast(),
    ];
    // SAFETY: Caller provides valid `[m_rows, K]` input, paired weights, and `[m_rows, N]` outputs.
    unsafe { func.launch([grid_x, 1, 1], [warp_threads, 1, 1], 0, stream, &mut params) }?;
    Ok(())
}

/// Fused gate/up projection followed by SwiGLU:
/// `out[m, n] = silu(dot(x[m], W[n])) * dot(x[m], W[n + N/2])`.
#[allow(clippy::too_many_arguments)]
pub fn linear_swiglu(
    cache: &KernelCache,
    ctx: &CudaContext,
    stream: &CudaStream,
    x_bf16: CUdeviceptr,
    gate_up_weight_ptr: CUdeviceptr,
    geom: &WeightGeometry,
    m_rows: usize,
    out: CUdeviceptr,
    out_dtype: LinearOutDType,
) -> OpsResult<()> {
    if m_rows == 0 {
        return Err(OpsError::InvalidShape(
            "linear_swiglu requires m_rows > 0".into(),
        ));
    }
    let mut qp = extract_quant_params(geom)?;
    let n_total = to_usize(geom.shape[0], "linear_swiglu N")?;
    let k = to_usize(geom.shape[1], "linear_swiglu K")?;
    if !n_total.is_multiple_of(2) || n_total == 0 {
        return Err(OpsError::InvalidShape(format!(
            "linear_swiglu requires even positive gate_up rows, got {n_total}"
        )));
    }
    let n_half = n_total / 2;
    let warp_threads = with_active_tuning(|t| t.ops.linear_fused_warp_threads);
    let grid_x = warp_grid_x(m_rows, n_half, warp_threads)?;
    let (mut m_u32, mut nh_u32, mut k_u32) = (
        to_u32(m_rows, "m_rows")?,
        to_u32(n_half, "n_half")?,
        to_u32(k, "k_cols")?,
    );
    let mut out_f32 = i32::from(out_dtype == LinearOutDType::F32);
    let module = cache.get_or_compile(ctx, FUSED_MOD, FUSED_SRC)?;
    let func = module.function("linear_swiglu_warp_kernel")?;
    let (mut px, mut pw, mut po) = (x_bf16, gate_up_weight_ptr, out);
    let mut params: [*mut c_void; 17] = [
        (&mut px as *mut CUdeviceptr).cast(),
        (&mut pw as *mut CUdeviceptr).cast(),
        (&mut po as *mut CUdeviceptr).cast(),
        (&mut m_u32 as *mut u32).cast(),
        (&mut nh_u32 as *mut u32).cast(),
        (&mut k_u32 as *mut u32).cast(),
        (&mut qp.quant_kind as *mut u32).cast(),
        (&mut qp.bits as *mut u32).cast(),
        (&mut qp.group_size as *mut u32).cast(),
        (&mut qp.code_row_bytes as *mut u64).cast(),
        (&mut qp.high_offset as *mut u64).cast(),
        (&mut qp.high_row_bytes as *mut u64).cast(),
        (&mut qp.scale_offset as *mut u64).cast(),
        (&mut qp.scale_row_bytes as *mut u64).cast(),
        (&mut qp.coeff_offset as *mut u64).cast(),
        (&mut qp.flag_arg as *mut i32).cast(),
        (&mut out_f32 as *mut i32).cast(),
    ];
    // SAFETY: Caller provides valid `[m_rows, K]` input, `[2*n_half, K]` gate/up weight, and `[m_rows, n_half]` out.
    unsafe { func.launch([grid_x, 1, 1], [warp_threads, 1, 1], 0, stream, &mut params) }?;
    Ok(())
}
