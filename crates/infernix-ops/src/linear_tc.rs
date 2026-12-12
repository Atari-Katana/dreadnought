//! Decode vec4 BF16 GEMV, quantized Tensor Core (`mma.sync.aligned.m16n8k16`) GEMM,
//! and fused epilogue operators (`linear_add`, `linear_pair`, `linear_swiglu`).

use std::ffi::c_void;

use infernix_core::cuda::{CUdeviceptr, CudaContext, CudaStream};
use infernix_core::tuning::{OpsTuning, with_active_tuning};
use infernix_core::weight::{QType, QuantLayout, WeightGeometry};

use crate::error::{OpsError, OpsResult};
use crate::kernel_cache::KernelCache;
use crate::linear::LinearOutDType;

pub use crate::linear_fused::{linear_add, linear_pair, linear_swiglu};

const TC_SRC: &str = concat!(
    include_str!("../kernels/quant_dot.cuh"),
    "\n",
    include_str!("../kernels/quant_dot_nvfp4.cuh"),
    "\n",
    include_str!("../kernels/quant_tile_smem.cuh"),
    "\n",
    include_str!("../kernels/linear_quant_tc.cu")
);
const TC_MOD: &str = "linear_quant_tc.cu";

fn quant_tc_defines(ops: &OpsTuning) -> [String; 6] {
    [
        format!("-DGEMV_MAX_M={}u", ops.gemv_vec4_max_m.max(1)),
        format!("-DQTC_BM={}u", ops.quant_tc_bm),
        format!("-DQTC_BN={}u", ops.quant_tc_bn),
        format!("-DQTC_BK={}u", ops.quant_tc_bk),
        format!("-DQTC_WARPS_M={}u", ops.quant_tc_warps_m),
        format!("-DQTC_WARPS_N={}u", ops.quant_tc_warps_n),
    ]
}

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
    let (gemv_max_m, vec4_threads) =
        with_active_tuning(|t| (t.ops.gemv_vec4_max_m, t.ops.linear_vec4_threads));
    if m_rows == 0 || m_rows > gemv_max_m || n_rows == 0 || k_cols == 0 || !k_cols.is_multiple_of(8)
    {
        return Err(OpsError::InvalidShape(format!(
            "linear_bf16_gemv_vec4 requires 1 <= m <= {gemv_max_m}, n > 0, k % 8 == 0; got m={m_rows} n={n_rows} k={k_cols}",
        )));
    }
    if (x_bf16 & 15) != 0 || (w_bf16 & 15) != 0 {
        return Err(OpsError::InvalidShape(
            "linear_bf16_gemv_vec4 requires 16-byte aligned x and w pointers".into(),
        ));
    }
    let mut n_u32 = to_u32(n_rows, "n_rows")?;
    let mut k_u32 = to_u32(k_cols, "k_cols")?;
    let mut add_i32 = i32::from(add_to_out);
    let mut out_f32 = i32::from(out_dtype == LinearOutDType::F32);
    let module = cache.get_or_compile_with(ctx, TC_MOD, TC_SRC, 1, false, || {
        with_active_tuning(|t| quant_tc_defines(&t.ops).to_vec())
    })?;
    let (mut px, mut pw, mut po) = (x_bf16, w_bf16, out);
    if m_rows == 1 && n_rows >= 2 {
        let warps = (n_rows.div_ceil(2)) as u64;
        let grid_x = u32::try_from((warps * 32).div_ceil(u64::from(vec4_threads)).max(1))
            .map_err(|_| OpsError::InvalidShape("vec4 GEMV grid overflow".into()))?;
        let func = module.function("linear_bf16_gemv_m1_2row_kernel")?;
        let mut params: [*mut c_void; 7] = [
            (&mut px as *mut CUdeviceptr).cast(),
            (&mut pw as *mut CUdeviceptr).cast(),
            (&mut po as *mut CUdeviceptr).cast(),
            (&mut n_u32 as *mut u32).cast(),
            (&mut k_u32 as *mut u32).cast(),
            (&mut add_i32 as *mut i32).cast(),
            (&mut out_f32 as *mut i32).cast(),
        ];
        // SAFETY: Caller provides valid 16-byte aligned `[1, k_cols]` BF16 input and `[n_rows, k_cols]` weight.
        unsafe { func.launch([grid_x, 1, 1], [vec4_threads, 1, 1], 0, stream, &mut params) }?;
        return Ok(());
    }
    let mut m_u32 = to_u32(m_rows, "m_rows")?;
    let threads_needed = (n_rows as u64)
        .checked_mul(32)
        .ok_or_else(|| OpsError::InvalidShape("vec4 GEMV thread overflow".into()))?;
    let grid_x = u32::try_from(threads_needed.div_ceil(u64::from(vec4_threads)).max(1))
        .map_err(|_| OpsError::InvalidShape("vec4 GEMV grid overflow".into()))?;
    let func = module.function("linear_bf16_gemv_vec4_kernel")?;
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
    unsafe { func.launch([grid_x, 1, 1], [vec4_threads, 1, 1], 0, stream, &mut params) }?;
    Ok(())
}

/// Tiled PTX `mma.sync.aligned.m16n8k16` quantized Tensor Core GEMM (`cc_major >= 8`)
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
    if m_rows == 0 {
        return Err(OpsError::InvalidShape(
            "linear_quant_tiled_tc requires m_rows > 0".into(),
        ));
    }
    let (quant_tc_bn, quant_tc_bm, tc_threads) = with_active_tuning(|t| {
        (
            t.ops.quant_tc_bn,
            t.ops.quant_tc_bm,
            32 * t.ops.quant_tc_warps_m * t.ops.quant_tc_warps_n,
        )
    });
    let mut qp = extract_quant_params(geom)?;
    let mut m_u32 = u32::try_from(m_rows)
        .map_err(|_| OpsError::InvalidShape("linear_quant_tiled_tc M overflows u32".into()))?;
    let mut n_u32 = u32::try_from(geom.shape[0])
        .map_err(|_| OpsError::InvalidShape("linear_quant_tiled_tc N overflows u32".into()))?;
    let mut k_u32 = u32::try_from(geom.shape[1])
        .map_err(|_| OpsError::InvalidShape("linear_quant_tiled_tc K overflows u32".into()))?;
    let grid_x = n_u32.div_ceil(quant_tc_bn).max(1);
    let grid_y = m_u32.div_ceil(quant_tc_bm).max(1);
    if grid_y > u32::from(u16::MAX) {
        return Err(OpsError::InvalidShape(
            "linear_quant_tiled_tc grid_y exceeds 65535".into(),
        ));
    }
    let mut add_i32 = i32::from(add_to_out);
    let mut out_f32 = i32::from(out_dtype == LinearOutDType::F32);
    let module = cache.get_or_compile_with(ctx, TC_MOD, TC_SRC, 1, false, || {
        with_active_tuning(|t| quant_tc_defines(&t.ops).to_vec())
    })?;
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
            [tc_threads, 1, 1],
            0,
            stream,
            &mut params,
        )
    }?;
    Ok(())
}

pub(crate) fn warp_grid_x(m_rows: usize, n_rows: usize, warp_threads: u32) -> OpsResult<u32> {
    let warps = m_rows
        .checked_mul(n_rows)
        .ok_or_else(|| OpsError::InvalidShape("M * N overflow".into()))?;
    let threads = warps
        .checked_mul(32)
        .ok_or_else(|| OpsError::InvalidShape("warp thread count overflow".into()))?;
    u32::try_from(threads.div_ceil(warp_threads as usize).max(1))
        .ok()
        .filter(|&g| g <= i32::MAX as u32)
        .ok_or_else(|| OpsError::InvalidShape("grid_x exceeds CUDA limit".into()))
}
