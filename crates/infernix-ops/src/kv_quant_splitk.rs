//! Split-K causal online-softmax GQA attention wrappers for `P=64` quantized paged KV caches.

use std::ffi::c_void;

use infernix_core::cuda::{CUdeviceptr, CudaContext, CudaStream};
use infernix_core::kv_format::KvCacheStorage;
use infernix_core::tuning::with_active_tuning;

use crate::error::{OpsError, OpsResult};
use crate::kernel_cache::{KernelCache, grid_1d};
use crate::kv_quant::{
    MOD_NAME, PagedKvPlanes, combined_kernel_source, paged_softmax_attention_quant_impl,
    validate_planes,
};

/// Evaluates Split-K causal online-softmax GQA attention over `P=64` quantized paged KV cache.
///
/// `partial_f32` must hold at least `q_tokens * n_heads * num_splits * (head_dim + 2) * 4` bytes.
#[allow(clippy::too_many_arguments)]
pub fn paged_softmax_attention_quant_splitk(
    cache: &KernelCache,
    ctx: &CudaContext,
    stream: &CudaStream,
    storage: KvCacheStorage,
    q: CUdeviceptr,
    planes: PagedKvPlanes,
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
    paged_softmax_attention_quant_splitk_impl(
        cache,
        ctx,
        stream,
        storage,
        q,
        planes,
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
pub(crate) fn paged_softmax_attention_quant_splitk_impl(
    cache: &KernelCache,
    ctx: &CudaContext,
    stream: &CudaStream,
    storage: KvCacheStorage,
    q: CUdeviceptr,
    planes: PagedKvPlanes,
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
            "paged_softmax_attention_quant_splitk: num_splits must be >= 1".into(),
        ));
    }
    if num_splits == 1 {
        return paged_softmax_attention_quant_impl(
            cache,
            ctx,
            stream,
            storage,
            q,
            planes,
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
            "paged_softmax_attention_quant_splitk invalid shape qt={q_tokens} h={n_heads}/{n_kv_heads} d={head_dim}"
        )));
    }
    if !n_heads.is_multiple_of(n_kv_heads) {
        return Err(OpsError::InvalidShape(format!(
            "GQA n_heads={n_heads} must be divisible by n_kv_heads={n_kv_heads}"
        )));
    }
    validate_planes(storage, head_dim, &planes)?;
    if q == 0 || out == 0 || page_table_i32 == 0 || partial_f32 == 0 {
        return Err(OpsError::InvalidShape(
            "paged_softmax_attention_quant_splitk requires non-null q, out, page_table, partial_f32"
                .into(),
        ));
    }

    let mut qt_u32 = u32::try_from(q_tokens)
        .map_err(|_| OpsError::InvalidShape("q_tokens overflows u32".into()))?;
    let mut past_u32 = u32::try_from(past_len)
        .map_err(|_| OpsError::InvalidShape("past_len overflows u32".into()))?;
    let mut nh_u32 = n_heads as u32;
    let mut nkv_u32 = n_kv_heads as u32;
    let mut hd_u32 = head_dim as u32;
    let mut sc = scale;
    let mut sw_u32 = u32::try_from(sliding_window)
        .map_err(|_| OpsError::InvalidShape("sliding_window overflows u32".into()))?;
    let mut st_u32 = u32::from(storage as u8);
    let mut splits_u32 = u32::try_from(num_splits)
        .map_err(|_| OpsError::InvalidShape("num_splits overflows u32".into()))?;

    let stage1_threads = q_tokens
        .checked_mul(n_heads)
        .and_then(|v| v.checked_mul(num_splits))
        .and_then(|v| v.checked_mul(32))
        .ok_or_else(|| {
            OpsError::InvalidShape("paged_softmax_attention_quant_splitk stage1 overflow".into())
        })?;
    let stage2_threads = q_tokens * n_heads * 32;

    let block = with_active_tuning(|t| t.ops.kv_quant_block_threads);
    let warps = (block / 32).max(1);
    let module =
        cache.get_or_compile_with(ctx, MOD_NAME, combined_kernel_source(), 1, false, || {
            vec![format!("-DKV_QUANT_WARPS={warps}u")]
        })?;
    let f1 = module.function("paged_softmax_attention_quant_splitk_stage1_kernel")?;
    let f2 = module.function("paged_softmax_attention_quant_splitk_combine_kernel")?;
    let (mut pq, mut pkd, mut pvd, mut pks, mut pvs, mut ppt, mut psink, mut pp, mut po, mut ppos) = (
        q,
        planes.k_data,
        planes.v_data,
        planes.k_scale,
        planes.v_scale,
        page_table_i32,
        sink_logits.unwrap_or(0),
        partial_f32,
        out,
        pos_ptr,
    );
    let mut p1: [*mut c_void; 18] = [
        (&mut pq as *mut CUdeviceptr).cast(),
        (&mut pkd as *mut CUdeviceptr).cast(),
        (&mut pvd as *mut CUdeviceptr).cast(),
        (&mut pks as *mut CUdeviceptr).cast(),
        (&mut pvs as *mut CUdeviceptr).cast(),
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
        (&mut st_u32 as *mut u32).cast(),
        (&mut splits_u32 as *mut u32).cast(),
        (&mut ppos as *mut CUdeviceptr).cast(),
    ];
    let mut p2: [*mut c_void; 7] = [
        (&mut pp as *mut CUdeviceptr).cast(),
        (&mut po as *mut CUdeviceptr).cast(),
        (&mut qt_u32 as *mut u32).cast(),
        (&mut nh_u32 as *mut u32).cast(),
        (&mut hd_u32 as *mut u32).cast(),
        (&mut st_u32 as *mut u32).cast(),
        (&mut splits_u32 as *mut u32).cast(),
    ];
    // SAFETY: Caller supplies valid Q/out BF16 buffers, KV planes, and sized `partial_f32`.
    unsafe {
        f1.launch(
            [grid_1d(stage1_threads, block), 1, 1],
            [block, 1, 1],
            0,
            stream,
            &mut p1,
        )?;
        f2.launch(
            [grid_1d(stage2_threads, block), 1, 1],
            [block, 1, 1],
            0,
            stream,
            &mut p2,
        )?;
    }
    Ok(())
}
