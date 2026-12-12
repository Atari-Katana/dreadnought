//! Host dispatch wrappers for GGML (GGUF) 13-format GPU linear projection and embedding gather.

use std::ffi::c_void;
use std::sync::OnceLock;

use infernix_core::cuda::{CUdeviceptr, CudaContext, CudaStream};
use infernix_core::ggml::{ggml_block_bytes, ggml_block_elems, is_ggml};
use infernix_core::tuning::with_active_tuning;
use infernix_core::weight::{QType, QuantLayout, WeightGeometry};

use crate::error::{OpsError, OpsResult};
use crate::kernel_cache::KernelCache;
use crate::linear::LinearOutDType;

const TABLES_A_CUH: &str = include_str!("../kernels/ggml_tables_a.cuh");
const TABLES_B_CUH: &str = include_str!("../kernels/ggml_tables_b.cuh");
const KERNEL_CU: &str = include_str!("../kernels/ggml_ops.cu");
const MOD_NAME: &str = "ggml_ops.cu";

fn combined_kernel_source() -> &'static str {
    static SRC: OnceLock<String> = OnceLock::new();
    SRC.get_or_init(|| {
        let mut s =
            String::with_capacity(TABLES_A_CUH.len() + TABLES_B_CUH.len() + KERNEL_CU.len() + 4);
        s.push_str(TABLES_A_CUH);
        s.push('\n');
        s.push_str(TABLES_B_CUH);
        s.push('\n');
        s.push_str(KERNEL_CU);
        s
    })
}

pub(crate) fn ggml_fmt_id(format: QType) -> OpsResult<u32> {
    match format {
        QType::GgmlQ2_0 => Ok(0),
        QType::GgmlQ4K => Ok(1),
        QType::GgmlQ5K => Ok(2),
        QType::GgmlQ6K => Ok(3),
        QType::GgmlIq2S => Ok(4),
        QType::GgmlIq3Xxs => Ok(5),
        QType::GgmlIq3S => Ok(6),
        QType::GgmlIq4Xs => Ok(7),
        QType::GgmlIq4Nl => Ok(8),
        QType::GgmlQ8_0 => Ok(9),
        QType::GgmlIq2Xxs => Ok(10),
        QType::GgmlIq2Xs => Ok(11),
        QType::GgmlQ5_0 => Ok(12),
        other => Err(OpsError::UnsupportedFormat(format!(
            "not a GGML block format: {other:?}"
        ))),
    }
}

/// Computes `y_out[m_rows, n_rows] = x_bf16[m_rows, k_cols] @ weight[n_rows, k_cols]^T`
/// on GPU for any of the 13 GGML block formats (`GgmlRows` or `GgmlTiles16`).
#[allow(clippy::too_many_arguments)]
pub fn ggml_linear_bf16(
    cache: &KernelCache,
    ctx: &CudaContext,
    stream: &CudaStream,
    x_bf16: CUdeviceptr,
    weight_ptr: CUdeviceptr,
    format: QType,
    layout: QuantLayout,
    m_rows: usize,
    n_rows: usize,
    k_cols: usize,
    y_out: CUdeviceptr,
    out_dtype: LinearOutDType,
) -> OpsResult<()> {
    if !is_ggml(format) {
        return Err(OpsError::UnsupportedFormat(format!(
            "ggml_linear_bf16 unsupported format {format:?}"
        )));
    }
    let tiles16 = match layout {
        QuantLayout::GgmlRows => 0i32,
        QuantLayout::GgmlTiles16 => {
            if ggml_block_elems(format) != 256 {
                return Err(OpsError::InvalidShape(format!(
                    "GgmlTiles16 requires 256-element blocks, got {format:?}"
                )));
            }
            1i32
        }
        other => {
            return Err(OpsError::UnsupportedFormat(format!(
                "ggml_linear_bf16 requires GgmlRows or GgmlTiles16, got {other:?}"
            )));
        }
    };
    let blk_elems = ggml_block_elems(format);
    let blk_bytes = ggml_block_bytes(format);
    if m_rows == 0 || n_rows == 0 || k_cols == 0 || !k_cols.is_multiple_of(blk_elems as usize) {
        return Err(OpsError::InvalidShape(format!(
            "ggml_linear_bf16 invalid shape m={m_rows} n={n_rows} k={k_cols} block_elems={blk_elems}"
        )));
    }

    let mut fmt_id = ggml_fmt_id(format)?;
    let mut m_u32 = u32::try_from(m_rows)
        .map_err(|_| OpsError::InvalidShape("ggml_linear m_rows overflows u32".into()))?;
    let mut n_u32 = u32::try_from(n_rows)
        .map_err(|_| OpsError::InvalidShape("ggml_linear n_rows overflows u32".into()))?;
    let mut k_u32 = u32::try_from(k_cols)
        .map_err(|_| OpsError::InvalidShape("ggml_linear k_cols overflows u32".into()))?;
    let (mut be_u32, mut bb_u32) = (blk_elems, blk_bytes);
    let mut t16_i32 = tiles16;
    let mut out_f32 = i32::from(out_dtype == LinearOutDType::F32);

    let block = with_active_tuning(|t| t.ops.ggml_block_threads);
    let warps = m_rows
        .checked_mul(n_rows)
        .ok_or_else(|| OpsError::InvalidShape("ggml_linear M*N overflow".into()))?;
    let threads = warps
        .checked_mul(32)
        .ok_or_else(|| OpsError::InvalidShape("ggml_linear thread count overflow".into()))?;
    let grid_x = u32::try_from(threads.div_ceil(block as usize).max(1))
        .ok()
        .filter(|&g| g <= i32::MAX as u32)
        .ok_or_else(|| OpsError::InvalidShape("ggml_linear grid_x overflow".into()))?;

    let module =
        cache.get_or_compile_with(ctx, MOD_NAME, combined_kernel_source(), 0, true, Vec::new)?;
    let func = module.function("ggml_linear_bf16_kernel")?;
    let (mut px, mut pw, mut po) = (x_bf16, weight_ptr, y_out);
    let mut params: [*mut c_void; 11] = [
        (&mut px as *mut CUdeviceptr).cast(),
        (&mut pw as *mut CUdeviceptr).cast(),
        (&mut po as *mut CUdeviceptr).cast(),
        (&mut m_u32 as *mut u32).cast(),
        (&mut n_u32 as *mut u32).cast(),
        (&mut k_u32 as *mut u32).cast(),
        (&mut fmt_id as *mut u32).cast(),
        (&mut be_u32 as *mut u32).cast(),
        (&mut bb_u32 as *mut u32).cast(),
        (&mut t16_i32 as *mut i32).cast(),
        (&mut out_f32 as *mut i32).cast(),
    ];
    // SAFETY: Valid `[m_rows, k_cols]` BF16 input, GGML weight buffer, and `[m_rows, n_rows]` output.
    unsafe { func.launch([grid_x, 1, 1], [block, 1, 1], 0, stream, &mut params) }?;
    Ok(())
}

/// Convenience wrapper for [`ggml_linear_bf16`] driven by a [`WeightGeometry`].
#[allow(clippy::too_many_arguments)]
pub fn ggml_linear_bf16_geom(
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
    if geom.shape.len() != 2 {
        return Err(OpsError::InvalidShape(
            "ggml_linear_bf16_geom requires rank-2 WeightGeometry".into(),
        ));
    }
    ggml_linear_bf16(
        cache,
        ctx,
        stream,
        x_bf16,
        weight_ptr,
        geom.format,
        geom.layout,
        m_rows,
        geom.shape[0] as usize,
        geom.shape[1] as usize,
        y_out,
        out_dtype,
    )
}

/// Gathers `ids_i32[tokens]` rows from a `GgmlRows` `[vocab, hidden]` block table into
/// `out_bf16[tokens, hidden]`, writing zeros for out-of-range ids (`< 0` or `>= vocab`).
#[allow(clippy::too_many_arguments)]
pub fn ggml_embed_bf16(
    cache: &KernelCache,
    ctx: &CudaContext,
    stream: &CudaStream,
    ids_i32: CUdeviceptr,
    table_ptr: CUdeviceptr,
    format: QType,
    vocab: usize,
    hidden: usize,
    tokens: usize,
    out_bf16: CUdeviceptr,
) -> OpsResult<()> {
    if !is_ggml(format) {
        return Err(OpsError::UnsupportedFormat(format!(
            "ggml_embed_bf16 unsupported format {format:?}"
        )));
    }
    let blk_elems = ggml_block_elems(format);
    let blk_bytes = ggml_block_bytes(format);
    if tokens == 0 || vocab == 0 || hidden == 0 || !hidden.is_multiple_of(blk_elems as usize) {
        return Err(OpsError::InvalidShape(format!(
            "ggml_embed_bf16 invalid shape tokens={tokens} vocab={vocab} hidden={hidden} block_elems={blk_elems}"
        )));
    }

    let mut fmt_id = ggml_fmt_id(format)?;
    let mut t_u32 = u32::try_from(tokens)
        .map_err(|_| OpsError::InvalidShape("ggml_embed tokens overflows u32".into()))?;
    let mut v_u32 = u32::try_from(vocab)
        .map_err(|_| OpsError::InvalidShape("ggml_embed vocab overflows u32".into()))?;
    let mut h_u32 = u32::try_from(hidden)
        .map_err(|_| OpsError::InvalidShape("ggml_embed hidden overflows u32".into()))?;
    let (mut be_u32, mut bb_u32) = (blk_elems, blk_bytes);

    let block = with_active_tuning(|t| t.ops.ggml_block_threads);
    let module =
        cache.get_or_compile_with(ctx, MOD_NAME, combined_kernel_source(), 0, true, Vec::new)?;
    let func = module.function("ggml_embed_bf16_kernel")?;
    let (mut pid, mut pt, mut po) = (ids_i32, table_ptr, out_bf16);
    let mut params: [*mut c_void; 9] = [
        (&mut pid as *mut CUdeviceptr).cast(),
        (&mut pt as *mut CUdeviceptr).cast(),
        (&mut po as *mut CUdeviceptr).cast(),
        (&mut t_u32 as *mut u32).cast(),
        (&mut v_u32 as *mut u32).cast(),
        (&mut h_u32 as *mut u32).cast(),
        (&mut fmt_id as *mut u32).cast(),
        (&mut be_u32 as *mut u32).cast(),
        (&mut bb_u32 as *mut u32).cast(),
    ];
    // SAFETY: Caller provides valid `[tokens]` I32 ids, `[vocab, hidden]` GGML table, and `[tokens, hidden]` BF16 out.
    unsafe { func.launch([t_u32, 1, 1], [block, 1, 1], 0, stream, &mut params) }?;
    Ok(())
}
