//! Decode vec4 BF16 GEMV, quantized Tensor Core (`mma.sync.aligned.m16n8k16`) GEMM,
//! and fused epilogue operators (`linear_add`, `linear_pair`, `linear_swiglu`).

use std::ffi::c_void;

use infernix_core::cuda::{CUdeviceptr, CudaContext, CudaStream};
use infernix_core::weight::{QType, QuantLayout, WeightGeometry};

use crate::error::{OpsError, OpsResult};
use crate::kernel_cache::KernelCache;
use crate::linear::LinearOutDType;

const TC_SRC: &str = include_str!("../kernels/linear_quant_tc.cu");
const FUSED_SRC: &str = include_str!("../kernels/linear_fused.cu");
const TC_MOD: &str = "linear_quant_tc.cu";
const FUSED_MOD: &str = "linear_fused.cu";

const VEC4_THREADS: u32 = 256;
const TC_THREADS: u32 = 128;
const TC_BM: u32 = 32;
const TC_BN: u32 = 64;
const WARP_THREADS: u32 = 256;

pub(crate) fn to_u32<T: TryInto<u32>>(v: T, name: &str) -> OpsResult<u32> {
    v.try_into()
        .map_err(|_| OpsError::InvalidShape(format!("{name} overflows u32")))
}

pub(crate) fn to_usize(v: u64, name: &str) -> OpsResult<usize> {
    usize::try_from(v).map_err(|_| OpsError::InvalidShape(format!("{name} overflows usize")))
}

pub(crate) struct QuantKernelParams {
    pub quant_kind: u32,
    pub bits: u32,
    pub group_size: u32,
    pub code_row_bytes: u64,
    pub high_offset: u64,
    pub high_row_bytes: u64,
    pub scale_offset: u64,
    pub scale_row_bytes: u64,
    pub coeff_offset: u64,
    pub flag_arg: i32,
}

pub(crate) fn extract_quant_params(geom: &WeightGeometry) -> OpsResult<QuantKernelParams> {
    if geom.shape.len() != 2 || geom.shape[0] == 0 || geom.shape[1] == 0 {
        return Err(OpsError::InvalidShape(format!(
            "expected non-empty rank-2 weight shape, got {:?}",
            geom.shape
        )));
    }
    let (quant_kind, bits, flag_arg) = match (geom.layout, geom.format) {
        (QuantLayout::Contiguous, QType::Bf16) => (0u32, 16u32, 0i32),
        (QuantLayout::RowScale, QType::Fp8E4M3FnRowBf16) => (1, 8, 0),
        (QuantLayout::RowScale, QType::Fp8E4M3FnRowF32) => (1, 8, 1),
        (QuantLayout::G32ScaleRows16, QType::Fp8E4M3FnG32E8M0) => (2, 8, 0),
        (QuantLayout::RowSplit, QType::Q2G64Fp16) => (3, 2, 0),
        (QuantLayout::RowSplit, QType::Q4G64Fp16) => (3, 4, 0),
        (QuantLayout::RowSplit, QType::Q5G64Fp16) => (3, 5, 0),
        (QuantLayout::RowSplit, QType::Q6G64Fp16) => (3, 6, 0),
        (QuantLayout::RowSplit, QType::Q8G32Fp16) => (3, 8, 0),
        (QuantLayout::BlockScaleK16M128x4, QType::Nvfp4) => (4, 4, 0),
        (QuantLayout::BlockScaleK16M128x4, QType::Nvfp4Mul) => (4, 4, 1),
        (QuantLayout::Rg16, QType::Nvfp4Mul) => (5, 4, 1),
        (layout, fmt) => {
            return Err(OpsError::UnsupportedFormat(format!(
                "unsupported quant TC/fused format={fmt:?}, layout={layout:?}"
            )));
        }
    };
    Ok(QuantKernelParams {
        quant_kind,
        bits,
        group_size: to_u32(geom.group_size, "group_size")?,
        code_row_bytes: geom.code_bytes_per_row,
        high_offset: geom.high_offset,
        high_row_bytes: geom.high_bytes_per_row,
        scale_offset: geom.scale_offset,
        scale_row_bytes: geom.scale_bytes_per_row,
        coeff_offset: geom.divisor_offset,
        flag_arg,
    })
}

/// Vectorized `uint4` (8x BF16) warp-reduced decode GEMV for `M < 8`, `K % 8 == 0`,
/// and 16-byte aligned `x_bf16`/`w_bf16`.
#[allow(clippy::too_many_arguments)]
pub fn linear_bf16_gemv_vec4(
    cache: &KernelCache,
    ctx: &CudaContext,
    stream: &CudaStream,
    x_bf16: CUdeviceptr,
    w_bf16: CUdeviceptr,
    m_rows: usize,
    n_rows: usize,
    k_cols: usize,
    out: CUdeviceptr,
    add_to_out: bool,
    out_dtype: LinearOutDType,
) -> OpsResult<()> {
    if m_rows == 0 || m_rows >= 8 || n_rows == 0 || k_cols == 0 || !k_cols.is_multiple_of(8) {
        return Err(OpsError::InvalidShape(format!(
            "linear_bf16_gemv_vec4 requires 1 <= m < 8, n > 0, k % 8 == 0; got m={m_rows} n={n_rows} k={k_cols}"
        )));
    }
    if (x_bf16 & 15) != 0 || (w_bf16 & 15) != 0 {
        return Err(OpsError::InvalidShape(
            "linear_bf16_gemv_vec4 requires 16-byte aligned x and w pointers".into(),
        ));
    }
    let mut m_u32 = to_u32(m_rows, "m_rows")?;
    let mut n_u32 = to_u32(n_rows, "n_rows")?;
    let mut k_u32 = to_u32(k_cols, "k_cols")?;
    let mut add_i32 = i32::from(add_to_out);
    let mut out_f32 = i32::from(out_dtype == LinearOutDType::F32);
    let threads_needed = (n_rows as u64)
        .checked_mul(32)
        .ok_or_else(|| OpsError::InvalidShape("vec4 GEMV thread overflow".into()))?;
    let grid_x = u32::try_from(threads_needed.div_ceil(u64::from(VEC4_THREADS)).max(1))
        .map_err(|_| OpsError::InvalidShape("vec4 GEMV grid overflow".into()))?;

    let module = cache.get_or_compile(ctx, TC_MOD, TC_SRC)?;
    let func = module.function("linear_bf16_gemv_vec4_kernel")?;
    let (mut px, mut pw, mut po) = (x_bf16, w_bf16, out);
    let mut params: [*mut c_void; 8] = [
        (&mut px as *mut CUdeviceptr).cast(),
        (&mut pw as *mut CUdeviceptr).cast(),
        (&mut po as *mut CUdeviceptr).cast(),
        (&mut m_u32 as *mut u32).cast(),
        (&mut n_u32 as *mut u32).cast(),
        (&mut k_u32 as *mut u32).cast(),
        (&mut add_i32 as *mut i32).cast(),
        (&mut out_f32 as *mut i32).cast(),
    ];
    // SAFETY: Caller provides valid 16-byte aligned `[m_rows, k_cols]` BF16 input and `[n_rows, k_cols]` weight.
    unsafe { func.launch([grid_x, 1, 1], [VEC4_THREADS, 1, 1], 0, stream, &mut params) }?;
    Ok(())
}

/// Tiled PTX `mma.sync.aligned.m16n8k16` quantized Tensor Core GEMM (`M >= 8`, `cc_major >= 8`)
/// with on-the-fly shared-memory dequantization for `Bf16`, `Fp8Row`, `Fp8G32E8M0`,
/// `RowSplit` (`Q2..Q8`), and `Nvfp4` (`BlockScale`/`Rg16`).
#[allow(clippy::too_many_arguments)]
pub fn linear_quant_tiled_tc(
    cache: &KernelCache,
    ctx: &CudaContext,
    stream: &CudaStream,
    x_bf16: CUdeviceptr,
    weight_ptr: CUdeviceptr,
    geom: &WeightGeometry,
    m_rows: usize,
    out: CUdeviceptr,
    add_to_out: bool,
    out_dtype: LinearOutDType,
) -> OpsResult<()> {
    if ctx.info().cc_major < 8 {
        return Err(OpsError::UnsupportedFormat(
            "linear_quant_tiled_tc requires cc_major >= 8".into(),
        ));
    }
    if m_rows < 8 {
        return Err(OpsError::InvalidShape(format!(
            "linear_quant_tiled_tc requires m_rows >= 8, got {m_rows}"
        )));
    }
    let mut qp = extract_quant_params(geom)?;
    let mut m_u32 = u32::try_from(m_rows)
        .map_err(|_| OpsError::InvalidShape("linear_quant_tiled_tc M overflows u32".into()))?;
    let mut n_u32 = u32::try_from(geom.shape[0])
        .map_err(|_| OpsError::InvalidShape("linear_quant_tiled_tc N overflows u32".into()))?;
    let mut k_u32 = u32::try_from(geom.shape[1])
        .map_err(|_| OpsError::InvalidShape("linear_quant_tiled_tc K overflows u32".into()))?;
    let grid_x = n_u32.div_ceil(TC_BN).max(1);
    let grid_y = m_u32.div_ceil(TC_BM).max(1);
    if grid_y > u32::from(u16::MAX) {
        return Err(OpsError::InvalidShape(
            "linear_quant_tiled_tc grid_y exceeds 65535".into(),
        ));
    }
    let mut add_i32 = i32::from(add_to_out);
    let mut out_f32 = i32::from(out_dtype == LinearOutDType::F32);

    let module = cache.get_or_compile(ctx, TC_MOD, TC_SRC)?;
    let func = module.function("linear_quant_tiled_tc_kernel")?;
    let (mut px, mut pw, mut po) = (x_bf16, weight_ptr, out);
    let mut params: [*mut c_void; 18] = [
        (&mut px as *mut CUdeviceptr).cast(),
        (&mut pw as *mut CUdeviceptr).cast(),
        (&mut po as *mut CUdeviceptr).cast(),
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
        (&mut add_i32 as *mut i32).cast(),
        (&mut out_f32 as *mut i32).cast(),
    ];
    // SAFETY: Caller provides valid `[m_rows, K]` BF16 input, weight payload matching `geom`, and `[m_rows, N]` out.
    unsafe {
        func.launch(
            [grid_x, grid_y, 1],
            [TC_THREADS, 1, 1],
            0,
            stream,
            &mut params,
        )
    }?;
    Ok(())
}

fn warp_grid_x(m_rows: usize, n_rows: usize) -> OpsResult<u32> {
    let warps = m_rows
        .checked_mul(n_rows)
        .ok_or_else(|| OpsError::InvalidShape("M * N overflow".into()))?;
    let threads = warps
        .checked_mul(32)
        .ok_or_else(|| OpsError::InvalidShape("warp thread count overflow".into()))?;
    u32::try_from(threads.div_ceil(WARP_THREADS as usize).max(1))
        .ok()
        .filter(|&g| g <= i32::MAX as u32)
        .ok_or_else(|| OpsError::InvalidShape("grid_x exceeds CUDA limit".into()))
}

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
    if geom.layout == QuantLayout::Contiguous
        && geom.format == QType::Bf16
        && m_rows < 8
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
    if m_rows >= 8
        && ctx.info().cc_major >= 8
        && m_rows.div_ceil(TC_BM as usize) <= usize::from(u16::MAX)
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

    let grid_x = warp_grid_x(m_rows, n)?;
    let (mut m_u32, mut n_u32, mut k_u32) = (
        to_u32(m_rows, "m_rows")?,
        to_u32(n, "n_rows")?,
        to_u32(k, "k_cols")?,
    );
    let mut out_f32 = i32::from(out_dtype == LinearOutDType::F32);
    let module = cache.get_or_compile(ctx, FUSED_MOD, FUSED_SRC)?;
    let func = module.function("linear_add_warp_kernel")?;
    let (mut px, mut pw, mut pr) = (x_bf16, weight_ptr, residual_inout);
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
    unsafe { func.launch([grid_x, 1, 1], [WARP_THREADS, 1, 1], 0, stream, &mut params) }?;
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
    let grid_x = warp_grid_x(m_rows, n)?;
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
    unsafe { func.launch([grid_x, 1, 1], [WARP_THREADS, 1, 1], 0, stream, &mut params) }?;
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
    let grid_x = warp_grid_x(m_rows, n_half)?;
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
    unsafe { func.launch([grid_x, 1, 1], [WARP_THREADS, 1, 1], 0, stream, &mut params) }?;
    Ok(())
}
