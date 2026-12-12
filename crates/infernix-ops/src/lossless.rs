//! Host dispatch wrappers for lossless deterministic `double` wide-accumulator GPU operators:
//! `lossless_linear`, `lossless_attention`, and `lossless_gated_delta_rule`.

use std::ffi::c_void;

use infernix_core::cuda::{CUdeviceptr, CudaContext, CudaStream};
use infernix_core::tuning::with_active_tuning;
use infernix_core::weight::WeightGeometry;

use crate::error::{OpsError, OpsResult};
use crate::kernel_cache::{KernelCache, grid_1d};
use crate::linear::LinearOutDType;
use crate::linear_tc::{extract_quant_params, to_u32, to_usize};

const KERNEL_SRC: &str = include_str!("../kernels/lossless_ops.cu");
const MOD_NAME: &str = "lossless_ops.cu";

/// Deterministic fixed-order `double` wide-accumulator linear projection
/// `out[M, N] = X[M, K] @ W[N, K]^T` with exact single-rounding BF16 or FP32 output.
#[allow(clippy::too_many_arguments)]
pub fn lossless_linear(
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
    if m_rows == 0 {
        return Err(OpsError::InvalidShape(
            "lossless_linear requires m_rows > 0".into(),
        ));
    }
    let mut qp = extract_quant_params(geom)?;
    let n = to_usize(geom.shape[0], "lossless_linear N")?;
    let total = m_rows
        .checked_mul(n)
        .ok_or_else(|| OpsError::InvalidShape("lossless_linear M*N overflow".into()))?;
    let (mut m_u32, mut n_u32, mut k_u32) = (
        to_u32(m_rows, "m_rows")?,
        to_u32(geom.shape[0], "n_rows")?,
        to_u32(geom.shape[1], "k_cols")?,
    );
    let mut out_f32 = i32::from(out_dtype == LinearOutDType::F32);

    let block = with_active_tuning(|t| t.ops.lossless_block_threads);
    let module = cache.get_or_compile_with(ctx, MOD_NAME, KERNEL_SRC, 0, true, Vec::new)?;
    let func = module.function("lossless_linear_kernel")?;
    let (mut px, mut pw, mut po) = (x_bf16, weight_ptr, y_out);
    let mut params: [*mut c_void; 17] = [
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
        (&mut out_f32 as *mut i32).cast(),
    ];
    // SAFETY: Caller supplies valid `[m_rows, K]` BF16 input, weight payload, and `[m_rows, N]` output.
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

/// Deterministic fixed-order `double` wide-accumulator causal GQA softmax attention over either
/// contiguous `[kv_len, n_kv_heads, head_dim]` BF16 K/V (`page_table_i32 = None`) or
/// `P=64` paged BF16 K/V (`page_table_i32 = Some(ptr)`).
#[allow(clippy::too_many_arguments)]
pub fn lossless_attention(
    cache: &KernelCache,
    ctx: &CudaContext,
    stream: &CudaStream,
    q_bf16: CUdeviceptr,
    k_bf16: CUdeviceptr,
    v_bf16: CUdeviceptr,
    page_table_i32: Option<CUdeviceptr>,
    out: CUdeviceptr,
    q_tokens: usize,
    past_len: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    scale: f64,
    sliding_window: usize,
    out_dtype: LinearOutDType,
) -> OpsResult<()> {
    if q_tokens == 0 || n_heads == 0 || n_kv_heads == 0 || head_dim == 0 || head_dim > 256 {
        return Err(OpsError::InvalidShape(format!(
            "lossless_attention invalid shape qt={q_tokens} h={n_heads}/{n_kv_heads} d={head_dim} (<=256)"
        )));
    }
    if !n_heads.is_multiple_of(n_kv_heads) {
        return Err(OpsError::InvalidShape(format!(
            "lossless_attention n_heads={n_heads} must be divisible by n_kv_heads={n_kv_heads}"
        )));
    }
    let (mut qt_u32, mut past_u32, mut nh_u32, mut nkv_u32, mut hd_u32, mut sw_u32) = (
        to_u32(q_tokens, "q_tokens")?,
        to_u32(past_len, "past_len")?,
        to_u32(n_heads, "n_heads")?,
        to_u32(n_kv_heads, "n_kv_heads")?,
        to_u32(head_dim, "head_dim")?,
        to_u32(sliding_window, "sliding_window")?,
    );
    let mut sc = scale;
    let mut out_f32 = i32::from(out_dtype == LinearOutDType::F32);
    let threads = q_tokens
        .checked_mul(n_heads)
        .and_then(|v| v.checked_mul(32))
        .ok_or_else(|| OpsError::InvalidShape("lossless_attention thread overflow".into()))?;

    let block = with_active_tuning(|t| t.ops.lossless_block_threads);
    let module = cache.get_or_compile_with(ctx, MOD_NAME, KERNEL_SRC, 0, true, Vec::new)?;
    let func = module.function("lossless_attention_kernel")?;
    let (mut pq, mut pk, mut pv, mut ppt, mut po) =
        (q_bf16, k_bf16, v_bf16, page_table_i32.unwrap_or(0), out);
    let mut params: [*mut c_void; 13] = [
        (&mut pq as *mut CUdeviceptr).cast(),
        (&mut pk as *mut CUdeviceptr).cast(),
        (&mut pv as *mut CUdeviceptr).cast(),
        (&mut ppt as *mut CUdeviceptr).cast(),
        (&mut po as *mut CUdeviceptr).cast(),
        (&mut qt_u32 as *mut u32).cast(),
        (&mut past_u32 as *mut u32).cast(),
        (&mut nh_u32 as *mut u32).cast(),
        (&mut nkv_u32 as *mut u32).cast(),
        (&mut hd_u32 as *mut u32).cast(),
        (&mut sc as *mut f64).cast(),
        (&mut sw_u32 as *mut u32).cast(),
        (&mut out_f32 as *mut i32).cast(),
    ];
    // SAFETY: Caller supplies valid Q/K/V BF16 buffers and `[q_tokens, n_heads, head_dim]` output.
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

/// Deterministic fixed-order `double` wide-accumulator Gated DeltaNet recurrence
/// with FP64 `state_inout[heads, d_k, d_v]` and exact single-rounding BF16/FP32 output.
#[allow(clippy::too_many_arguments)]
pub fn lossless_gated_delta_rule(
    cache: &KernelCache,
    ctx: &CudaContext,
    stream: &CudaStream,
    q_bf16: CUdeviceptr,
    k_bf16: CUdeviceptr,
    v_bf16: CUdeviceptr,
    g_f32: CUdeviceptr,
    beta_bf16: CUdeviceptr,
    state_inout_f64: CUdeviceptr,
    out: CUdeviceptr,
    heads: usize,
    tokens: usize,
    d_k: usize,
    d_v: usize,
    normalize_qk: bool,
    out_dtype: LinearOutDType,
) -> OpsResult<()> {
    if heads == 0 || tokens == 0 || d_k == 0 || d_v == 0 || d_k > 512 {
        return Err(OpsError::InvalidShape(format!(
            "lossless_gated_delta_rule invalid shape heads={heads} tokens={tokens} d_k={d_k} d_v={d_v} (d_k<=512)"
        )));
    }
    let (mut h_u32, mut t_u32, mut dk_u32, mut dv_u32) = (
        to_u32(heads, "heads")?,
        to_u32(tokens, "tokens")?,
        to_u32(d_k, "d_k")?,
        to_u32(d_v, "d_v")?,
    );
    let mut norm_i32 = i32::from(normalize_qk);
    let mut out_f32 = i32::from(out_dtype == LinearOutDType::F32);

    let (gdn_min, gdn_max) = with_active_tuning(|t| (t.ops.gdn_block_min, t.ops.gdn_block_max));
    let module = cache.get_or_compile_with(ctx, MOD_NAME, KERNEL_SRC, 0, true, Vec::new)?;
    let func = module.function("lossless_gated_delta_rule_kernel")?;
    let (mut pq, mut pk, mut pv, mut pg, mut pb, mut pst, mut po) = (
        q_bf16,
        k_bf16,
        v_bf16,
        g_f32,
        beta_bf16,
        state_inout_f64,
        out,
    );
    let mut params: [*mut c_void; 13] = [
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
        (&mut norm_i32 as *mut i32).cast(),
        (&mut out_f32 as *mut i32).cast(),
    ];
    let block_x = to_u32(d_v.clamp(gdn_min as usize, gdn_max as usize), "block_x")?;
    // SAFETY: Caller supplies valid `[tokens, heads, d_k/d_v]` BF16 inputs, `[tokens, heads]` FP32/BF16 gates, and `[heads, d_k, d_v]` FP64 state.
    unsafe { func.launch([h_u32, 1, 1], [block_x, 1, 1], 0, stream, &mut params) }?;
    Ok(())
}
