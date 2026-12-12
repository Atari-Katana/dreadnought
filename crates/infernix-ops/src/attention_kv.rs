//! Host dispatch wrappers for `P=64` paged KV cache append and online-softmax GQA attention.

use std::ffi::c_void;

use infernix_core::cuda::{CUdeviceptr, CudaContext, CudaStream};
use infernix_core::tuning::with_active_tuning;

use crate::error::{OpsError, OpsResult};
use crate::kernel_cache::{KernelCache, grid_1d};
pub use crate::kv_quant_dev::{
    kv_cache_append_bf16_pos_dev, paged_softmax_attention_bf16_pos_dev,
    paged_softmax_attention_bf16_splitk_pos_dev,
};

const KERNEL_SRC: &str = include_str!("../kernels/attention_kv.cu");
const MOD_NAME: &str = "attention_kv.cu";

fn block() -> u32 {
    with_active_tuning(|t| t.ops.attention_block_threads)
}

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
    kv_cache_append_bf16_impl(
        cache,
        ctx,
        stream,
        k_in,
        v_in,
        k_cache,
        v_cache,
        page_table_i32,
        start_pos,
        0,
        tokens,
        n_kv_heads,
        head_dim,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn kv_cache_append_bf16_impl(
    cache: &KernelCache,
    ctx: &CudaContext,
    stream: &CudaStream,
    k_in: CUdeviceptr,
    v_in: CUdeviceptr,
    k_cache: CUdeviceptr,
    v_cache: CUdeviceptr,
    page_table_i32: CUdeviceptr,
    start_pos: usize,
    pos_ptr: CUdeviceptr,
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

    let vec8_ok = head_dim.is_multiple_of(8) && ((k_in | v_in | k_cache | v_cache) & 15) == 0;
    let (kname, launch_elems) = if vec8_ok {
        ("kv_cache_append_bf16_vec8_kernel", total / 8)
    } else {
        ("kv_cache_append_bf16_kernel", total)
    };

    let module = cache.get_or_compile(ctx, MOD_NAME, KERNEL_SRC)?;
    let func = module.function(kname)?;
    let (mut pki, mut pvi, mut pkc, mut pvc, mut ppt, mut ppos) =
        (k_in, v_in, k_cache, v_cache, page_table_i32, pos_ptr);
    let mut params: [*mut c_void; 10] = [
        (&mut pki as *mut CUdeviceptr).cast(),
        (&mut pvi as *mut CUdeviceptr).cast(),
        (&mut pkc as *mut CUdeviceptr).cast(),
        (&mut pvc as *mut CUdeviceptr).cast(),
        (&mut ppt as *mut CUdeviceptr).cast(),
        (&mut sp_u32 as *mut u32).cast(),
        (&mut t_u32 as *mut u32).cast(),
        (&mut nkv_u32 as *mut u32).cast(),
        (&mut hd_u32 as *mut u32).cast(),
        (&mut ppos as *mut CUdeviceptr).cast(),
    ];
    let b = block();
    // SAFETY: Caller supplies valid paged KV backing covering `[start_pos + tokens]` pages.
    unsafe {
        func.launch(
            [grid_1d(launch_elems, b), 1, 1],
            [b, 1, 1],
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
    paged_softmax_attention_bf16_impl(
        cache,
        ctx,
        stream,
        q,
        k_cache,
        v_cache,
        page_table_i32,
        out,
        q_tokens,
        past_len,
        0,
        n_heads,
        n_kv_heads,
        head_dim,
        scale,
        sliding_window,
        sink_logits,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn paged_softmax_attention_bf16_impl(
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
    pos_ptr: CUdeviceptr,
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
    let (mut pq, mut pkc, mut pvc, mut ppt, mut psink, mut po, mut ppos) = (
        q,
        k_cache,
        v_cache,
        page_table_i32,
        sink_logits.unwrap_or(0),
        out,
        pos_ptr,
    );
    let mut params: [*mut c_void; 14] = [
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
        (&mut ppos as *mut CUdeviceptr).cast(),
    ];
    let b = block();
    // SAFETY: Caller supplies valid device buffers for `q_tokens` queries and `past_len + q_tokens` KV tokens.
    unsafe {
        func.launch(
            [grid_1d(threads_needed, b), 1, 1],
            [b, 1, 1],
            0,
            stream,
            &mut params,
        )
    }?;
    Ok(())
}

/// Evaluates Split-K causal online-softmax GQA attention over `P=64` paged BF16 KV cache.
///
/// `partial_f32` must hold at least `q_tokens * n_heads * num_splits * (head_dim + 2) * 4` bytes.
#[allow(clippy::too_many_arguments)]
pub fn paged_softmax_attention_bf16_splitk(
    cache: &KernelCache,
    ctx: &CudaContext,
    stream: &CudaStream,
    q: CUdeviceptr,
    k_cache: CUdeviceptr,
    v_cache: CUdeviceptr,
    page_table_i32: CUdeviceptr,
    partial_f32: CUdeviceptr,
    out: CUdeviceptr,
    q_tokens: usize,
    past_len: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    scale: f32,
    sliding_window: usize,
    sink_logits: Option<CUdeviceptr>,
    num_splits: usize,
) -> OpsResult<()> {
    paged_softmax_attention_bf16_splitk_impl(
        cache,
        ctx,
        stream,
        q,
        k_cache,
        v_cache,
        page_table_i32,
        partial_f32,
        out,
        q_tokens,
        past_len,
        0,
        n_heads,
        n_kv_heads,
        head_dim,
        scale,
        sliding_window,
        sink_logits,
        num_splits,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn paged_softmax_attention_bf16_splitk_impl(
    cache: &KernelCache,
    ctx: &CudaContext,
    stream: &CudaStream,
    q: CUdeviceptr,
    k_cache: CUdeviceptr,
    v_cache: CUdeviceptr,
    page_table_i32: CUdeviceptr,
    partial_f32: CUdeviceptr,
    out: CUdeviceptr,
    q_tokens: usize,
    past_len: usize,
    pos_ptr: CUdeviceptr,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    scale: f32,
    sliding_window: usize,
    sink_logits: Option<CUdeviceptr>,
    num_splits: usize,
) -> OpsResult<()> {
    if num_splits == 0 {
        return Err(OpsError::InvalidShape(
            "paged_softmax_attention_bf16_splitk: num_splits must be >= 1".into(),
        ));
    }
    if num_splits == 1 {
        return paged_softmax_attention_bf16_impl(
            cache,
            ctx,
            stream,
            q,
            k_cache,
            v_cache,
            page_table_i32,
            out,
            q_tokens,
            past_len,
            pos_ptr,
            n_heads,
            n_kv_heads,
            head_dim,
            scale,
            sliding_window,
            sink_logits,
        );
    }
    if q_tokens == 0 || n_heads == 0 || n_kv_heads == 0 || head_dim == 0 || head_dim > 256 {
        return Err(OpsError::InvalidShape(format!(
            "paged_softmax_attention_bf16_splitk invalid shape qt={q_tokens} h={n_heads}/{n_kv_heads} d={head_dim} (<=256)"
        )));
    }
    if !n_heads.is_multiple_of(n_kv_heads) {
        return Err(OpsError::InvalidShape(format!(
            "GQA n_heads={n_heads} must be divisible by n_kv_heads={n_kv_heads}"
        )));
    }
    if partial_f32 == 0 {
        return Err(OpsError::InvalidShape(
            "paged_softmax_attention_bf16_splitk requires non-null partial_f32".into(),
        ));
    }

    let mut qt_u32 = q_tokens as u32;
    let mut past_u32 = past_len as u32;
    let mut nh_u32 = n_heads as u32;
    let mut nkv_u32 = n_kv_heads as u32;
    let mut hd_u32 = head_dim as u32;
    let mut sc = scale;
    let mut sw_u32 = sliding_window as u32;
    let mut splits_u32 = u32::try_from(num_splits)
        .map_err(|_| OpsError::InvalidShape("num_splits overflows u32".into()))?;

    let b = block();
    let stage1_threads = q_tokens * n_heads * num_splits * 32;
    let stage2_threads = q_tokens * n_heads * 32;

    let module = cache.get_or_compile(ctx, MOD_NAME, KERNEL_SRC)?;
    let f1 = module.function("paged_softmax_attention_bf16_splitk_stage1_kernel")?;
    let f2 = module.function("paged_softmax_attention_bf16_splitk_combine_kernel")?;

    let (mut pq, mut pkc, mut pvc, mut ppt, mut psink, mut pp, mut po, mut ppos) = (
        q,
        k_cache,
        v_cache,
        page_table_i32,
        sink_logits.unwrap_or(0),
        partial_f32,
        out,
        pos_ptr,
    );
    let mut p1: [*mut c_void; 15] = [
        (&mut pq as *mut CUdeviceptr).cast(),
        (&mut pkc as *mut CUdeviceptr).cast(),
        (&mut pvc as *mut CUdeviceptr).cast(),
        (&mut ppt as *mut CUdeviceptr).cast(),
        (&mut psink as *mut CUdeviceptr).cast(),
        (&mut pp as *mut CUdeviceptr).cast(),
        (&mut qt_u32 as *mut u32).cast(),
        (&mut past_u32 as *mut u32).cast(),
        (&mut nh_u32 as *mut u32).cast(),
        (&mut nkv_u32 as *mut u32).cast(),
        (&mut hd_u32 as *mut u32).cast(),
        (&mut sc as *mut f32).cast(),
        (&mut sw_u32 as *mut u32).cast(),
        (&mut splits_u32 as *mut u32).cast(),
        (&mut ppos as *mut CUdeviceptr).cast(),
    ];
    let mut p2: [*mut c_void; 6] = [
        (&mut pp as *mut CUdeviceptr).cast(),
        (&mut po as *mut CUdeviceptr).cast(),
        (&mut qt_u32 as *mut u32).cast(),
        (&mut nh_u32 as *mut u32).cast(),
        (&mut hd_u32 as *mut u32).cast(),
        (&mut splits_u32 as *mut u32).cast(),
    ];
    // SAFETY: Caller provides valid device buffers and `partial_f32` of required capacity.
    unsafe {
        f1.launch(
            [grid_1d(stage1_threads, b), 1, 1],
            [b, 1, 1],
            0,
            stream,
            &mut p1,
        )?;
        f2.launch(
            [grid_1d(stage2_threads, b), 1, 1],
            [b, 1, 1],
            0,
            stream,
            &mut p2,
        )?;
    }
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
    let b = block();
    // SAFETY: Valid `[n_tokens, n_heads, head_dim]` BF16 Q/K/V/out buffers on device.
    unsafe {
        func.launch(
            [grid_1d(threads, b), 1, 1],
            [b, 1, 1],
            0,
            stream,
            &mut params,
        )
    }?;
    Ok(())
}
