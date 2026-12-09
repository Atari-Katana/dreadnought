//! Host dispatch wrappers for `P=64` paged KV cache append and online-softmax GQA attention.

use std::ffi::c_void;

use infernix_core::cuda::{CUdeviceptr, CudaContext, CudaStream};

use crate::error::{OpsError, OpsResult};
use crate::kernel_cache::{KernelCache, grid_1d};

const KERNEL_SRC: &str = include_str!("../kernels/attention_kv.cu");
const MOD_NAME: &str = "attention_kv.cu";
const BLOCK: u32 = 256;

/// Appends `[tokens, n_kv_heads, head_dim]` BF16 K/V tensors into `P=64` physical page buffers
/// indexed by `page_table_i32`.
#[allow(clippy::too_many_arguments)]
pub fn kv_cache_append_bf16(
    cache: &KernelCache,
    ctx: &CudaContext,
    stream: &CudaStream,
    k_in: CUdeviceptr,
    v_in: CUdeviceptr,
    k_cache: CUdeviceptr,
    v_cache: CUdeviceptr,
    page_table_i32: CUdeviceptr,
    start_pos: usize,
    tokens: usize,
    n_kv_heads: usize,
    head_dim: usize,
) -> OpsResult<()> {
    if tokens == 0 || n_kv_heads == 0 || head_dim == 0 {
        return Err(OpsError::InvalidShape(
            "kv_cache_append_bf16: zero dimension".into(),
        ));
    }
    let mut sp_u32 = u32::try_from(start_pos)
        .map_err(|_| OpsError::InvalidShape("kv_cache_append start_pos overflows u32".into()))?;
    let mut t_u32 = u32::try_from(tokens)
        .map_err(|_| OpsError::InvalidShape("kv_cache_append tokens overflows u32".into()))?;
    let mut nkv_u32 = n_kv_heads as u32;
    let mut hd_u32 = head_dim as u32;
    let total = tokens
        .checked_mul(n_kv_heads)
        .and_then(|v| v.checked_mul(head_dim))
        .ok_or_else(|| OpsError::InvalidShape("kv_cache_append element overflow".into()))?;

    let module = cache.get_or_compile(ctx, MOD_NAME, KERNEL_SRC)?;
    let func = module.function("kv_cache_append_bf16_kernel")?;
    let (mut pki, mut pvi, mut pkc, mut pvc, mut ppt) =
        (k_in, v_in, k_cache, v_cache, page_table_i32);
    let mut params: [*mut c_void; 9] = [
        (&mut pki as *mut CUdeviceptr).cast(),
        (&mut pvi as *mut CUdeviceptr).cast(),
        (&mut pkc as *mut CUdeviceptr).cast(),
        (&mut pvc as *mut CUdeviceptr).cast(),
        (&mut ppt as *mut CUdeviceptr).cast(),
        (&mut sp_u32 as *mut u32).cast(),
        (&mut t_u32 as *mut u32).cast(),
        (&mut nkv_u32 as *mut u32).cast(),
        (&mut hd_u32 as *mut u32).cast(),
    ];
    // SAFETY: Caller supplies valid paged KV backing covering `[start_pos + tokens]` pages.
    unsafe {
        func.launch(
            [grid_1d(total, BLOCK), 1, 1],
            [BLOCK, 1, 1],
            0,
            stream,
            &mut params,
        )
    }?;
    Ok(())
}

/// Evaluates causal online-softmax GQA attention over `P=64` paged BF16 KV cache.
#[allow(clippy::too_many_arguments)]
pub fn paged_softmax_attention_bf16(
    cache: &KernelCache,
    ctx: &CudaContext,
    stream: &CudaStream,
    q: CUdeviceptr,
    k_cache: CUdeviceptr,
    v_cache: CUdeviceptr,
    page_table_i32: CUdeviceptr,
    out: CUdeviceptr,
    q_tokens: usize,
    past_len: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    scale: f32,
    sliding_window: usize,
    sink_logits: Option<CUdeviceptr>,
) -> OpsResult<()> {
    if q_tokens == 0 || n_heads == 0 || n_kv_heads == 0 || head_dim == 0 || head_dim > 256 {
        return Err(OpsError::InvalidShape(format!(
            "paged_softmax_attention_bf16 invalid shape qt={q_tokens} h={n_heads}/{n_kv_heads} d={head_dim} (<=256)"
        )));
    }
    if !n_heads.is_multiple_of(n_kv_heads) {
        return Err(OpsError::InvalidShape(format!(
            "GQA n_heads={n_heads} must be divisible by n_kv_heads={n_kv_heads}"
        )));
    }
    let mut qt_u32 = q_tokens as u32;
    let mut past_u32 = past_len as u32;
    let mut nh_u32 = n_heads as u32;
    let mut nkv_u32 = n_kv_heads as u32;
    let mut hd_u32 = head_dim as u32;
    let mut sc = scale;
    let mut sw_u32 = sliding_window as u32;

    let warps_needed = q_tokens * n_heads;
    let threads_needed = warps_needed * 32;

    let module = cache.get_or_compile(ctx, MOD_NAME, KERNEL_SRC)?;
    let func = module.function("paged_softmax_attention_bf16_kernel")?;
    let (mut pq, mut pkc, mut pvc, mut ppt, mut psink, mut po) = (
        q,
        k_cache,
        v_cache,
        page_table_i32,
        sink_logits.unwrap_or(0),
        out,
    );
    let mut params: [*mut c_void; 13] = [
        (&mut pq as *mut CUdeviceptr).cast(),
        (&mut pkc as *mut CUdeviceptr).cast(),
        (&mut pvc as *mut CUdeviceptr).cast(),
        (&mut ppt as *mut CUdeviceptr).cast(),
        (&mut psink as *mut CUdeviceptr).cast(),
        (&mut po as *mut CUdeviceptr).cast(),
        (&mut qt_u32 as *mut u32).cast(),
        (&mut past_u32 as *mut u32).cast(),
        (&mut nh_u32 as *mut u32).cast(),
        (&mut nkv_u32 as *mut u32).cast(),
        (&mut hd_u32 as *mut u32).cast(),
        (&mut sc as *mut f32).cast(),
        (&mut sw_u32 as *mut u32).cast(),
    ];
    // SAFETY: Caller supplies valid device buffers for `q_tokens` queries and `past_len + q_tokens` KV tokens.
    unsafe {
        func.launch(
            [grid_1d(threads_needed, BLOCK), 1, 1],
            [BLOCK, 1, 1],
            0,
            stream,
            &mut params,
        )
    }?;
    Ok(())
}

/// Evaluates unmasked bidirectional multi-head attention over contiguous `[n_tokens, n_heads, head_dim]` BF16 Q, K, V.
#[allow(clippy::too_many_arguments)]
pub fn bidirectional_softmax_attention_bf16(
    cache: &KernelCache,
    ctx: &CudaContext,
    stream: &CudaStream,
    q: CUdeviceptr,
    k: CUdeviceptr,
    v: CUdeviceptr,
    out: CUdeviceptr,
    n_tokens: usize,
    n_heads: usize,
    head_dim: usize,
    scale: f32,
) -> OpsResult<()> {
    if n_tokens == 0 || n_heads == 0 || head_dim == 0 || head_dim > 256 {
        return Err(OpsError::InvalidShape(format!(
            "bidirectional_softmax_attention_bf16 invalid shape n={n_tokens} h={n_heads} d={head_dim}"
        )));
    }
    let mut nt_u32 = n_tokens as u32;
    let mut nh_u32 = n_heads as u32;
    let mut hd_u32 = head_dim as u32;
    let mut sc = scale;
    let threads = n_tokens * n_heads * 32;

    let module = cache.get_or_compile(ctx, MOD_NAME, KERNEL_SRC)?;
    let func = module.function("bidirectional_softmax_attention_bf16_kernel")?;
    let (mut pq, mut pk, mut pv, mut po) = (q, k, v, out);
    let mut params: [*mut c_void; 8] = [
        (&mut pq as *mut CUdeviceptr).cast(),
        (&mut pk as *mut CUdeviceptr).cast(),
        (&mut pv as *mut CUdeviceptr).cast(),
        (&mut po as *mut CUdeviceptr).cast(),
        (&mut nt_u32 as *mut u32).cast(),
        (&mut nh_u32 as *mut u32).cast(),
        (&mut hd_u32 as *mut u32).cast(),
        (&mut sc as *mut f32).cast(),
    ];
    // SAFETY: Valid `[n_tokens, n_heads, head_dim]` BF16 Q/K/V/out buffers on device.
    unsafe {
        func.launch(
            [grid_1d(threads, BLOCK), 1, 1],
            [BLOCK, 1, 1],
            0,
            stream,
            &mut params,
        )
    }?;
    Ok(())
}
