//! Host dispatch wrappers for fused mixer projections:
//! `attn_input_proj`, `gdn_input_proj`, `gdn_gating_proj`, `hyper_connection_mix`, and `ple_project`.

use std::ffi::c_void;

use infernix_core::cuda::{CUdeviceptr, CudaContext, CudaStream};
use infernix_core::tuning::with_active_tuning;
use infernix_core::weight::WeightGeometry;

use crate::error::{OpsError, OpsResult};
use crate::kernel_cache::KernelCache;
use crate::linear::{LinearOutDType, linear};
use crate::linear_tc::{extract_quant_params, to_u32, to_usize};
use crate::stream_mix::{hc_gates_bf16, hc_mix_collapse_bf16};

pub use crate::mixer_ple::{ple_embed_fp8, ple_project, ple_project_scratch_bytes};

pub(crate) const KERNEL_SRC: &str = concat!(
    include_str!("../kernels/quant_dot.cuh"),
    "\n",
    include_str!("../kernels/quant_dot_nvfp4.cuh"),
    "\n",
    include_str!("../kernels/mixer_proj.cu")
);
pub(crate) const MOD_NAME: &str = "mixer_proj.cu";

pub(crate) fn block() -> u32 {
    with_active_tuning(|t| t.ops.mixer_block_threads)
}

pub(crate) fn align_up_256(n: usize) -> OpsResult<usize> {
    let align = with_active_tuning(|t| t.ops.mixer_scratch_alignment.max(16));
    n.checked_add(align - 1)
        .map(|v| (v / align) * align)
        .ok_or_else(|| OpsError::InvalidShape("scratch size overflow".into()))
}

pub(crate) fn checked_bf16_bytes(rows: usize, cols: usize, label: &str) -> OpsResult<usize> {
    rows.checked_mul(cols)
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(|| OpsError::InvalidShape(format!("{label}: size overflow")))
}

fn write_quant_params(dst: &mut [*mut c_void; 10], qp: &mut crate::linear_tc::QuantKernelParams) {
    *dst = [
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
    ];
}

fn warp_grid_x(m_rows: usize, n_rows: usize) -> OpsResult<u32> {
    let warps = m_rows
        .checked_mul(n_rows)
        .ok_or_else(|| OpsError::InvalidShape("M * N overflow".into()))?;
    let threads = warps
        .checked_mul(32)
        .ok_or_else(|| OpsError::InvalidShape("thread count overflow".into()))?;
    u32::try_from(threads.div_ceil(block() as usize).max(1))
        .ok()
        .filter(|&g| g <= i32::MAX as u32)
        .ok_or_else(|| OpsError::InvalidShape("grid_x exceeds CUDA limit".into()))
}

/// Fused single-parent attention input projection writing `[Q, K, Gate, V]` directly into
/// independent contiguous BF16 outputs (`gate_rows = 0` and `gate_out = 0` for 3-output Q/K/V).
#[allow(clippy::too_many_arguments)]
pub fn attn_input_proj(
    cache: &KernelCache,
    ctx: &CudaContext,
    stream: &CudaStream,
    x_bf16: CUdeviceptr,
    weight_ptr: CUdeviceptr,
    geom: &WeightGeometry,
    q_out: CUdeviceptr,
    k_out: CUdeviceptr,
    gate_out: CUdeviceptr,
    v_out: CUdeviceptr,
    m_rows: usize,
    q_rows: usize,
    k_rows: usize,
    gate_rows: usize,
    v_rows: usize,
) -> OpsResult<()> {
    if m_rows == 0 || q_rows == 0 || k_rows == 0 || v_rows == 0 {
        return Err(OpsError::InvalidShape(
            "attn_input_proj requires positive m_rows, q_rows, k_rows, v_rows".into(),
        ));
    }
    if gate_rows > 0 && gate_out == 0 {
        return Err(OpsError::InvalidShape(
            "attn_input_proj requires non-null gate_out when gate_rows > 0".into(),
        ));
    }
    let mut qp = extract_quant_params(geom)?;
    let n_total = q_rows
        .checked_add(k_rows)
        .and_then(|v| v.checked_add(gate_rows))
        .and_then(|v| v.checked_add(v_rows))
        .ok_or_else(|| OpsError::InvalidShape("attn_input_proj row sum overflow".into()))?;
    if to_usize(geom.shape[0], "attn_input_proj rows")? != n_total {
        return Err(OpsError::InvalidShape(format!(
            "attn_input_proj weight rows {} != q+k+gate+v={n_total}",
            geom.shape[0]
        )));
    }
    let grid_x = warp_grid_x(m_rows, n_total)?;
    let (mut m_u32, mut qr_u32, mut kr_u32, mut gr_u32, mut vr_u32, mut k_u32) = (
        to_u32(m_rows, "m_rows")?,
        to_u32(q_rows, "q_rows")?,
        to_u32(k_rows, "k_rows")?,
        to_u32(gate_rows, "gate_rows")?,
        to_u32(v_rows, "v_rows")?,
        to_u32(geom.shape[1], "k_cols")?,
    );
    let module = cache.get_or_compile(ctx, MOD_NAME, KERNEL_SRC)?;
    let func = module.function("attn_input_proj_kernel")?;
    let (mut px, mut pw, mut pq, mut pk, mut pg, mut pv) =
        (x_bf16, weight_ptr, q_out, k_out, gate_out, v_out);
    let mut params: [*mut c_void; 22] = [std::ptr::null_mut(); 22];
    params[..12].copy_from_slice(&[
        (&mut px as *mut CUdeviceptr).cast(),
        (&mut pw as *mut CUdeviceptr).cast(),
        (&mut pq as *mut CUdeviceptr).cast(),
        (&mut pk as *mut CUdeviceptr).cast(),
        (&mut pg as *mut CUdeviceptr).cast(),
        (&mut pv as *mut CUdeviceptr).cast(),
        (&mut m_u32 as *mut u32).cast(),
        (&mut qr_u32 as *mut u32).cast(),
        (&mut kr_u32 as *mut u32).cast(),
        (&mut gr_u32 as *mut u32).cast(),
        (&mut vr_u32 as *mut u32).cast(),
        (&mut k_u32 as *mut u32).cast(),
    ]);
    let mut qp_ptrs = [std::ptr::null_mut(); 10];
    write_quant_params(&mut qp_ptrs, &mut qp);
    params[12..].copy_from_slice(&qp_ptrs);
    // SAFETY: Caller supplies valid `[m_rows, K]` BF16 input, parent weight, and split outputs.
    unsafe { func.launch([grid_x, 1, 1], [block(), 1, 1], 0, stream, &mut params) }?;
    Ok(())
}

/// Fused single-parent Gated DeltaNet input projection writing `[Q, K, V]` into `qkv_out`
/// and `Z` into `z_out`.
#[allow(clippy::too_many_arguments)]
pub fn gdn_input_proj(
    cache: &KernelCache,
    ctx: &CudaContext,
    stream: &CudaStream,
    x_bf16: CUdeviceptr,
    weight_ptr: CUdeviceptr,
    geom: &WeightGeometry,
    qkv_out: CUdeviceptr,
    z_out: CUdeviceptr,
    m_rows: usize,
    qkv_rows: usize,
    z_rows: usize,
) -> OpsResult<()> {
    if m_rows == 0 || qkv_rows == 0 || z_rows == 0 {
        return Err(OpsError::InvalidShape(
            "gdn_input_proj requires positive m_rows, qkv_rows, z_rows".into(),
        ));
    }
    let mut qp = extract_quant_params(geom)?;
    let n_total = qkv_rows
        .checked_add(z_rows)
        .ok_or_else(|| OpsError::InvalidShape("gdn_input_proj row sum overflow".into()))?;
    if to_usize(geom.shape[0], "gdn_input_proj rows")? != n_total {
        return Err(OpsError::InvalidShape(format!(
            "gdn_input_proj weight rows {} != qkv+z={n_total}",
            geom.shape[0]
        )));
    }
    let grid_x = warp_grid_x(m_rows, n_total)?;
    let (mut m_u32, mut qkv_u32, mut z_u32, mut k_u32) = (
        to_u32(m_rows, "m_rows")?,
        to_u32(qkv_rows, "qkv_rows")?,
        to_u32(z_rows, "z_rows")?,
        to_u32(geom.shape[1], "k_cols")?,
    );
    let module = cache.get_or_compile(ctx, MOD_NAME, KERNEL_SRC)?;
    let func = module.function("gdn_input_proj_kernel")?;
    let (mut px, mut pw, mut pqkv, mut pz) = (x_bf16, weight_ptr, qkv_out, z_out);
    let mut params: [*mut c_void; 18] = [std::ptr::null_mut(); 18];
    params[..8].copy_from_slice(&[
        (&mut px as *mut CUdeviceptr).cast(),
        (&mut pw as *mut CUdeviceptr).cast(),
        (&mut pqkv as *mut CUdeviceptr).cast(),
        (&mut pz as *mut CUdeviceptr).cast(),
        (&mut m_u32 as *mut u32).cast(),
        (&mut qkv_u32 as *mut u32).cast(),
        (&mut z_u32 as *mut u32).cast(),
        (&mut k_u32 as *mut u32).cast(),
    ]);
    let mut qp_ptrs = [std::ptr::null_mut(); 10];
    write_quant_params(&mut qp_ptrs, &mut qp);
    params[8..].copy_from_slice(&qp_ptrs);
    // SAFETY: Caller supplies valid `[m_rows, K]` input, `[qkv_rows+z_rows, K]` weight, and outputs.
    unsafe { func.launch([grid_x, 1, 1], [block(), 1, 1], 0, stream, &mut params) }?;
    Ok(())
}

/// Fused GDN control projection:
/// `a = W_a @ x`, `b = W_b @ x`, `g = -exp(A_log) * softplus(a + dt_bias)`, `beta = sigmoid(b)`.
#[allow(clippy::too_many_arguments)]
pub fn gdn_gating_proj(
    cache: &KernelCache,
    ctx: &CudaContext,
    stream: &CudaStream,
    x_bf16: CUdeviceptr,
    ab_weight_ptr: CUdeviceptr,
    geom: &WeightGeometry,
    a_log_f32: CUdeviceptr,
    dt_bias_f32: CUdeviceptr,
    g_out_f32: CUdeviceptr,
    beta_out_f32: CUdeviceptr,
    m_rows: usize,
    heads: usize,
) -> OpsResult<()> {
    if m_rows == 0 || heads == 0 {
        return Err(OpsError::InvalidShape(
            "gdn_gating_proj requires positive m_rows and heads".into(),
        ));
    }
    let mut qp = extract_quant_params(geom)?;
    let exp_rows = 2usize
        .checked_mul(heads)
        .ok_or_else(|| OpsError::InvalidShape("gdn_gating_proj 2*heads overflow".into()))?;
    if to_usize(geom.shape[0], "gdn_gating_proj rows")? != exp_rows {
        return Err(OpsError::InvalidShape(format!(
            "gdn_gating_proj weight rows {} != 2*heads={exp_rows}",
            geom.shape[0]
        )));
    }
    let grid_x = warp_grid_x(m_rows, heads)?;
    let (mut m_u32, mut h_u32, mut k_u32) = (
        to_u32(m_rows, "m_rows")?,
        to_u32(heads, "heads")?,
        to_u32(geom.shape[1], "k_cols")?,
    );
    let module = cache.get_or_compile(ctx, MOD_NAME, KERNEL_SRC)?;
    let func = module.function("gdn_gating_proj_kernel")?;
    let (mut px, mut pw, mut pal, mut pdb, mut pg, mut pb) = (
        x_bf16,
        ab_weight_ptr,
        a_log_f32,
        dt_bias_f32,
        g_out_f32,
        beta_out_f32,
    );
    let mut params: [*mut c_void; 19] = [std::ptr::null_mut(); 19];
    params[..9].copy_from_slice(&[
        (&mut px as *mut CUdeviceptr).cast(),
        (&mut pw as *mut CUdeviceptr).cast(),
        (&mut pal as *mut CUdeviceptr).cast(),
        (&mut pdb as *mut CUdeviceptr).cast(),
        (&mut pg as *mut CUdeviceptr).cast(),
        (&mut pb as *mut CUdeviceptr).cast(),
        (&mut m_u32 as *mut u32).cast(),
        (&mut h_u32 as *mut u32).cast(),
        (&mut k_u32 as *mut u32).cast(),
    ]);
    let mut qp_ptrs = [std::ptr::null_mut(); 10];
    write_quant_params(&mut qp_ptrs, &mut qp);
    params[9..].copy_from_slice(&qp_ptrs);
    // SAFETY: Caller supplies valid `[m_rows, K]` input, `[2*heads, K]` weight, and `[m_rows, heads]` outputs.
    unsafe { func.launch([grid_x, 1, 1], [block(), 1, 1], 0, stream, &mut params) }?;
    Ok(())
}

/// Scratch bytes required by [`hyper_connection_mix`].
pub fn hyper_connection_mix_scratch_bytes(
    tokens: usize,
    streams: usize,
    rank: usize,
    hidden: usize,
    with_inject: bool,
) -> OpsResult<usize> {
    let sh = streams
        .checked_mul(hidden)
        .ok_or_else(|| OpsError::InvalidShape("streams*hidden overflow".into()))?;
    let down_rows = rank
        .checked_add(if with_inject { streams } else { 0 })
        .ok_or_else(|| OpsError::InvalidShape("down_rows overflow".into()))?;
    let rn_b = align_up_256(checked_bf16_bytes(tokens, sh, "hc_rn")?)?;
    let z_b = align_up_256(checked_bf16_bytes(tokens, down_rows, "hc_z")?)?;
    let m_b = align_up_256(checked_bf16_bytes(tokens, rank, "hc_m")?)?;
    let u_b = align_up_256(checked_bf16_bytes(tokens, sh, "hc_u")?)?;
    rn_b.checked_add(z_b)
        .and_then(|v| v.checked_add(m_b))
        .and_then(|v| v.checked_add(u_b))
        .ok_or_else(|| OpsError::InvalidShape("hc scratch total overflow".into()))
}

/// Evaluates Hyper-Connection mixer:
/// per-stream unit-offset RMSNorm -> `W_down` -> SiLU/2*sigmoid gates -> `W_up` -> collapse.
#[allow(clippy::too_many_arguments)]
pub fn hyper_connection_mix(
    cache: &KernelCache,
    ctx: &CudaContext,
    stream: &CudaStream,
    residual_bf16: CUdeviceptr,
    norm_weight_bf16: CUdeviceptr,
    down_weight_ptr: CUdeviceptr,
    down_geom: &WeightGeometry,
    up_weight_ptr: CUdeviceptr,
    up_geom: &WeightGeometry,
    tokens: usize,
    streams: usize,
    rank: usize,
    hidden: usize,
    eps: f32,
    x_out_bf16: CUdeviceptr,
    inject_out_f32: Option<CUdeviceptr>,
    scratch: CUdeviceptr,
) -> OpsResult<()> {
    if tokens == 0 || streams == 0 || rank == 0 || hidden == 0 {
        return Err(OpsError::InvalidShape(
            "hyper_connection_mix requires positive dimensions".into(),
        ));
    }
    let sh = streams
        .checked_mul(hidden)
        .ok_or_else(|| OpsError::InvalidShape("streams*hidden overflow".into()))?;
    let down_rows = rank
        .checked_add(if inject_out_f32.is_some() { streams } else { 0 })
        .ok_or_else(|| OpsError::InvalidShape("down_rows overflow".into()))?;
    if down_geom.shape != [down_rows as u64, sh as u64] || up_geom.shape != [sh as u64, rank as u64]
    {
        return Err(OpsError::InvalidShape(format!(
            "hyper_connection_mix geometry mismatch: down={:?} up={:?}",
            down_geom.shape, up_geom.shape
        )));
    }

    let rn_off = 0usize;
    let z_off = align_up_256(checked_bf16_bytes(tokens, sh, "hc_rn")?)?;
    let m_off = z_off
        .checked_add(align_up_256(checked_bf16_bytes(
            tokens, down_rows, "hc_z",
        )?)?)
        .ok_or_else(|| OpsError::InvalidShape("hc m_off overflow".into()))?;
    let u_off = m_off
        .checked_add(align_up_256(checked_bf16_bytes(tokens, rank, "hc_m")?)?)
        .ok_or_else(|| OpsError::InvalidShape("hc u_off overflow".into()))?;

    let rn_ptr = scratch + rn_off as u64;
    let z_ptr = scratch + z_off as u64;
    let m_ptr = scratch + m_off as u64;
    let u_ptr = scratch + u_off as u64;

    let module = cache.get_or_compile(ctx, MOD_NAME, KERNEL_SRC)?;
    let norm_fn = module.function("hc_per_stream_rmsnorm_kernel")?;
    let (mut pr, mut pnw, mut prn) = (residual_bf16, norm_weight_bf16, rn_ptr);
    let (mut t_u32, mut s_u32, mut h_u32, mut eps_f) = (
        to_u32(tokens, "tokens")?,
        to_u32(streams, "streams")?,
        to_u32(hidden, "hidden")?,
        eps,
    );
    let norm_grid_x = to_u32(
        tokens
            .checked_mul(streams)
            .ok_or_else(|| OpsError::InvalidShape("hc norm grid overflow".into()))?,
        "hc norm grid",
    )?;
    let mut norm_params: [*mut c_void; 7] = [
        (&mut pr as *mut CUdeviceptr).cast(),
        (&mut pnw as *mut CUdeviceptr).cast(),
        (&mut prn as *mut CUdeviceptr).cast(),
        (&mut t_u32 as *mut u32).cast(),
        (&mut s_u32 as *mut u32).cast(),
        (&mut h_u32 as *mut u32).cast(),
        (&mut eps_f as *mut f32).cast(),
    ];
    // SAFETY: Valid `[tokens, streams * hidden]` BF16 buffers.
    unsafe {
        norm_fn.launch(
            [norm_grid_x, 1, 1],
            [block(), 1, 1],
            0,
            stream,
            &mut norm_params,
        )
    }?;

    linear(
        cache,
        ctx,
        stream,
        rn_ptr,
        down_weight_ptr,
        down_geom,
        tokens,
        z_ptr,
        LinearOutDType::Bf16,
    )?;
    hc_gates_bf16(
        cache,
        ctx,
        stream,
        z_ptr,
        m_ptr,
        inject_out_f32,
        tokens,
        rank,
        streams,
    )?;
    linear(
        cache,
        ctx,
        stream,
        m_ptr,
        up_weight_ptr,
        up_geom,
        tokens,
        u_ptr,
        LinearOutDType::Bf16,
    )?;
    hc_mix_collapse_bf16(
        cache, ctx, stream, u_ptr, rn_ptr, x_out_bf16, tokens, streams, hidden,
    )?;
    Ok(())
}
