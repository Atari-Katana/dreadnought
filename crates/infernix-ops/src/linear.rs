//! Quantized and dense linear matrix multiplication (`Y[M, N] = X[M, K] @ W[N, K]^T`)
//! dispatched over `WeightGeometry` on GPU.

use std::ffi::c_void;

use infernix_core::cuda::{CUdeviceptr, CudaContext, CudaStream};
use infernix_core::weight::{QType, QuantLayout, WeightGeometry};

use crate::error::{OpsError, OpsResult};
use crate::kernel_cache::KernelCache;

const ROW_SRC: &str = include_str!("../kernels/linear_row.cu");
const BLOCK_SRC: &str = include_str!("../kernels/linear_block.cu");
const TILED_SRC: &str = include_str!("../kernels/linear_tiled.cu");
const ROW_MOD: &str = "linear_row.cu";
const BLOCK_MOD: &str = "linear_block.cu";
const TILED_MOD: &str = "linear_tiled.cu";
const BLOCK_THREADS: u32 = 256;
const TILED_THREADS: u32 = 128;
const TILED_BM: u32 = 32;
const TILED_BN: u32 = 64;
const TILED_MIN_M: usize = 8;

/// Output scalar precision supported by [`linear`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LinearOutDType {
    Bf16,
    F32,
}

/// Computes `y_out[m_rows, N] = x_bf16[m_rows, K] @ weight[N, K]^T` on GPU using exact
/// geometry-driven decoding for `Contiguous` (`Bf16`), `RowSplit` (`Q2/Q4/Q5/Q6/Q8`),
/// `RowScale` (`Fp8RowBf16/F32`), `BlockScaleK16M128x4` (`Nvfp4/Nvfp4Mul`),
/// `G32ScaleRows16` (`Fp8G32E8M0`), and `Rg16` (`Nvfp4Mul`).
#[allow(clippy::too_many_arguments)]
pub fn linear(
    cache: &KernelCache,
    ctx: &CudaContext,
    stream: &CudaStream,
    x_bf16: CUdeviceptr,
    weight_ptr: CUdeviceptr,
    geom: &WeightGeometry,
    m_rows: usize,
    y_out: CUdeviceptr,
    out_dtype: LinearOutDType,
) -> OpsResult<()> {
    if m_rows == 0 || geom.shape.len() != 2 || geom.shape[0] == 0 || geom.shape[1] == 0 {
        return Err(OpsError::InvalidShape(format!(
            "linear requires m_rows > 0 and non-empty rank-2 weight shape, got m={m_rows}, shape={:?}",
            geom.shape
        )));
    }
    let mut m_u32 = u32::try_from(m_rows)
        .map_err(|_| OpsError::InvalidShape("linear m_rows overflows u32".into()))?;
    let mut n_u32 = u32::try_from(geom.shape[0])
        .map_err(|_| OpsError::InvalidShape("linear N overflows u32".into()))?;
    let mut k_u32 = u32::try_from(geom.shape[1])
        .map_err(|_| OpsError::InvalidShape("linear K overflows u32".into()))?;
    let warps_total = m_rows
        .checked_mul(n_u32 as usize)
        .ok_or_else(|| OpsError::InvalidShape("linear M*N overflow".into()))?;
    let threads_needed = warps_total
        .checked_mul(32)
        .ok_or_else(|| OpsError::InvalidShape("linear warp thread count overflow".into()))?;
    let grid_x_u64 = (threads_needed as u64)
        .div_ceil(u64::from(BLOCK_THREADS))
        .max(1);
    let grid_x = u32::try_from(grid_x_u64)
        .ok()
        .filter(|&g| g <= i32::MAX as u32)
        .ok_or_else(|| {
            OpsError::InvalidShape(format!(
                "linear grid_x {grid_x_u64} exceeds CUDA max gridDim.x ({})",
                i32::MAX
            ))
        })?;
    let mut out_f32 = i32::from(out_dtype == LinearOutDType::F32);
    let (mut px, mut pw, mut po) = (x_bf16, weight_ptr, y_out);

    let use_quant_tc = m_rows >= TILED_MIN_M
        && ctx.info().cc_major >= 8
        && m_u32.div_ceil(TILED_BM) <= u32::from(u16::MAX);

    match (geom.layout, geom.format) {
        (QuantLayout::Contiguous, QType::Bf16) => {
            if use_quant_tc {
                let module = cache.get_or_compile(ctx, TILED_MOD, TILED_SRC)?;
                let func = module.function("linear_bf16_tiled_kernel")?;
                let grid_x_tiled = n_u32.div_ceil(TILED_BN).max(1);
                let grid_y_tiled = m_u32.div_ceil(TILED_BM).max(1);
                let mut params: [*mut c_void; 7] = [
                    (&mut px as *mut CUdeviceptr).cast(),
                    (&mut pw as *mut CUdeviceptr).cast(),
                    (&mut po as *mut CUdeviceptr).cast(),
                    (&mut m_u32 as *mut u32).cast(),
                    (&mut n_u32 as *mut u32).cast(),
                    (&mut k_u32 as *mut u32).cast(),
                    (&mut out_f32 as *mut i32).cast(),
                ];
                // SAFETY: Valid `[m, k]` BF16 input, `[n, k]` BF16 weight, `[m, n]` out.
                unsafe {
                    func.launch(
                        [grid_x_tiled, grid_y_tiled, 1],
                        [TILED_THREADS, 1, 1],
                        0,
                        stream,
                        &mut params,
                    )
                }?;
                Ok(())
            } else if m_rows < TILED_MIN_M
                && (k_u32 as usize).is_multiple_of(8)
                && (x_bf16 & 15) == 0
                && (weight_ptr & 15) == 0
            {
                crate::linear_tc::linear_bf16_gemv_vec4(
                    cache,
                    ctx,
                    stream,
                    x_bf16,
                    weight_ptr,
                    m_rows,
                    n_u32 as usize,
                    k_u32 as usize,
                    y_out,
                    false,
                    out_dtype,
                )
            } else {
                let module = cache.get_or_compile(ctx, ROW_MOD, ROW_SRC)?;
                let func = module.function("linear_bf16_kernel")?;
                let mut params: [*mut c_void; 7] = [
                    (&mut px as *mut CUdeviceptr).cast(),
                    (&mut pw as *mut CUdeviceptr).cast(),
                    (&mut po as *mut CUdeviceptr).cast(),
                    (&mut m_u32 as *mut u32).cast(),
                    (&mut n_u32 as *mut u32).cast(),
                    (&mut k_u32 as *mut u32).cast(),
                    (&mut out_f32 as *mut i32).cast(),
                ];
                // SAFETY: Valid `[m, k]` BF16 input, `[n, k]` BF16 weight, `[m, n]` out.
                unsafe {
                    func.launch(
                        [grid_x, 1, 1],
                        [BLOCK_THREADS, 1, 1],
                        0,
                        stream,
                        &mut params,
                    )
                }?;
                Ok(())
            }
        }
        (
            QuantLayout::RowSplit,
            QType::Q2G64Fp16
            | QType::Q4G64Fp16
            | QType::Q5G64Fp16
            | QType::Q6G64Fp16
            | QType::Q8G32Fp16,
        ) => {
            if use_quant_tc {
                return crate::linear_tc::linear_quant_tiled_tc(
                    cache, ctx, stream, x_bf16, weight_ptr, geom, m_rows, y_out, false, out_dtype,
                );
            }
            let mut bits = match geom.format {
                QType::Q2G64Fp16 => 2u32,
                QType::Q4G64Fp16 => 4,
                QType::Q5G64Fp16 => 5,
                QType::Q6G64Fp16 => 6,
                QType::Q8G32Fp16 => 8,
                _ => unreachable!(),
            };
            let mut group_size = geom.group_size as u32;
            let mut code_row = geom.code_bytes_per_row;
            let mut high_off = geom.high_offset;
            let mut high_row = geom.high_bytes_per_row;
            let mut scale_off = geom.scale_offset;
            let mut scale_row = geom.scale_bytes_per_row;
            let module = cache.get_or_compile(ctx, ROW_MOD, ROW_SRC)?;
            let func = module.function("linear_row_split_kernel")?;
            let mut params: [*mut c_void; 14] = [
                (&mut px as *mut CUdeviceptr).cast(),
                (&mut pw as *mut CUdeviceptr).cast(),
                (&mut po as *mut CUdeviceptr).cast(),
                (&mut m_u32 as *mut u32).cast(),
                (&mut n_u32 as *mut u32).cast(),
                (&mut k_u32 as *mut u32).cast(),
                (&mut bits as *mut u32).cast(),
                (&mut group_size as *mut u32).cast(),
                (&mut code_row as *mut u64).cast(),
                (&mut high_off as *mut u64).cast(),
                (&mut high_row as *mut u64).cast(),
                (&mut scale_off as *mut u64).cast(),
                (&mut scale_row as *mut u64).cast(),
                (&mut out_f32 as *mut i32).cast(),
            ];
            // SAFETY: Matches exact `WeightGeometry` plane layout in device memory.
            unsafe {
                func.launch(
                    [grid_x, 1, 1],
                    [BLOCK_THREADS, 1, 1],
                    0,
                    stream,
                    &mut params,
                )
            }?;
            Ok(())
        }
        (QuantLayout::RowScale, QType::Fp8E4M3FnRowBf16 | QType::Fp8E4M3FnRowF32) => {
            if use_quant_tc {
                return crate::linear_tc::linear_quant_tiled_tc(
                    cache, ctx, stream, x_bf16, weight_ptr, geom, m_rows, y_out, false, out_dtype,
                );
            }
            let mut scale_off = geom.scale_offset;
            let mut scale_is_f32 = i32::from(geom.format == QType::Fp8E4M3FnRowF32);
            let module = cache.get_or_compile(ctx, BLOCK_MOD, BLOCK_SRC)?;
            let func = module.function("linear_fp8_row_kernel")?;
            let mut params: [*mut c_void; 9] = [
                (&mut px as *mut CUdeviceptr).cast(),
                (&mut pw as *mut CUdeviceptr).cast(),
                (&mut po as *mut CUdeviceptr).cast(),
                (&mut m_u32 as *mut u32).cast(),
                (&mut n_u32 as *mut u32).cast(),
                (&mut k_u32 as *mut u32).cast(),
                (&mut scale_off as *mut u64).cast(),
                (&mut scale_is_f32 as *mut i32).cast(),
                (&mut out_f32 as *mut i32).cast(),
            ];
            // SAFETY: Matches `RowScale` device buffer geometry.
            unsafe {
                func.launch(
                    [grid_x, 1, 1],
                    [BLOCK_THREADS, 1, 1],
                    0,
                    stream,
                    &mut params,
                )
            }?;
            Ok(())
        }
        (QuantLayout::BlockScaleK16M128x4, QType::Nvfp4 | QType::Nvfp4Mul) => {
            if use_quant_tc {
                return crate::linear_tc::linear_quant_tiled_tc(
                    cache, ctx, stream, x_bf16, weight_ptr, geom, m_rows, y_out, false, out_dtype,
                );
            }
            let mut scale_off = geom.scale_offset;
            let mut coeff_off = geom.divisor_offset;
            let mut mul_coeff = i32::from(geom.format == QType::Nvfp4Mul);
            let module = cache.get_or_compile(ctx, BLOCK_MOD, BLOCK_SRC)?;
            let func = module.function("linear_nvfp4_block_scale_kernel")?;
            let mut params: [*mut c_void; 10] = [
                (&mut px as *mut CUdeviceptr).cast(),
                (&mut pw as *mut CUdeviceptr).cast(),
                (&mut po as *mut CUdeviceptr).cast(),
                (&mut m_u32 as *mut u32).cast(),
                (&mut n_u32 as *mut u32).cast(),
                (&mut k_u32 as *mut u32).cast(),
                (&mut scale_off as *mut u64).cast(),
                (&mut coeff_off as *mut u64).cast(),
                (&mut mul_coeff as *mut i32).cast(),
                (&mut out_f32 as *mut i32).cast(),
            ];
            // SAFETY: Matches `BlockScaleK16M128x4` device buffer geometry.
            unsafe {
                func.launch(
                    [grid_x, 1, 1],
                    [BLOCK_THREADS, 1, 1],
                    0,
                    stream,
                    &mut params,
                )
            }?;
            Ok(())
        }
        (QuantLayout::G32ScaleRows16, QType::Fp8E4M3FnG32E8M0) => {
            if use_quant_tc {
                return crate::linear_tc::linear_quant_tiled_tc(
                    cache, ctx, stream, x_bf16, weight_ptr, geom, m_rows, y_out, false, out_dtype,
                );
            }
            let mut scale_off = geom.scale_offset;
            let module = cache.get_or_compile(ctx, BLOCK_MOD, BLOCK_SRC)?;
            let func = module.function("linear_fp8_g32_rows16_kernel")?;
            let mut params: [*mut c_void; 8] = [
                (&mut px as *mut CUdeviceptr).cast(),
                (&mut pw as *mut CUdeviceptr).cast(),
                (&mut po as *mut CUdeviceptr).cast(),
                (&mut m_u32 as *mut u32).cast(),
                (&mut n_u32 as *mut u32).cast(),
                (&mut k_u32 as *mut u32).cast(),
                (&mut scale_off as *mut u64).cast(),
                (&mut out_f32 as *mut i32).cast(),
            ];
            // SAFETY: Matches `G32ScaleRows16` device buffer geometry.
            unsafe {
                func.launch(
                    [grid_x, 1, 1],
                    [BLOCK_THREADS, 1, 1],
                    0,
                    stream,
                    &mut params,
                )
            }?;
            Ok(())
        }
        (QuantLayout::Rg16, QType::Nvfp4Mul) => {
            if use_quant_tc {
                return crate::linear_tc::linear_quant_tiled_tc(
                    cache, ctx, stream, x_bf16, weight_ptr, geom, m_rows, y_out, false, out_dtype,
                );
            }
            let mut coeff_off = geom.divisor_offset;
            let module = cache.get_or_compile(ctx, BLOCK_MOD, BLOCK_SRC)?;
            let func = module.function("linear_nvfp4_rg16_kernel")?;
            let mut params: [*mut c_void; 8] = [
                (&mut px as *mut CUdeviceptr).cast(),
                (&mut pw as *mut CUdeviceptr).cast(),
                (&mut po as *mut CUdeviceptr).cast(),
                (&mut m_u32 as *mut u32).cast(),
                (&mut n_u32 as *mut u32).cast(),
                (&mut k_u32 as *mut u32).cast(),
                (&mut coeff_off as *mut u64).cast(),
                (&mut out_f32 as *mut i32).cast(),
            ];
            // SAFETY: Matches `Rg16` device buffer geometry.
            unsafe {
                func.launch(
                    [grid_x, 1, 1],
                    [BLOCK_THREADS, 1, 1],
                    0,
                    stream,
                    &mut params,
                )
            }?;
            Ok(())
        }
        (layout, fmt) => Err(OpsError::UnsupportedFormat(format!(
            "linear GPU dispatch unsupported for format={fmt:?}, layout={layout:?}"
        ))),
    }
}
