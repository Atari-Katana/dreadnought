//! Device-pointer position (`pos_ptr: const int*`) paged KV dispatch wrappers for CUDA Graph capture.

use infernix_core::cuda::{CUdeviceptr, CudaContext, CudaStream};
use infernix_core::kv_format::KvCacheStorage;

use crate::attention_kv::{
    kv_cache_append_bf16_impl, paged_softmax_attention_bf16_impl,
    paged_softmax_attention_bf16_splitk_impl,
};
use crate::error::OpsResult;
use crate::kernel_cache::KernelCache;
use crate::kv_quant::{
    PagedKvPlanes, kv_cache_append_quant_impl, paged_softmax_attention_quant_impl,
};
use crate::kv_quant_splitk::paged_softmax_attention_quant_splitk_impl;

/// Device-position variant of `kv_cache_append_bf16` reading `start_pos` from `pos_ptr` (`i32*`).
#[allow(clippy::too_many_arguments)]
pub fn kv_cache_append_bf16_pos_dev(
    cache: &KernelCache,
    ctx: &CudaContext,
    stream: &CudaStream,
    k_in: CUdeviceptr,
    v_in: CUdeviceptr,
    k_cache: CUdeviceptr,
    v_cache: CUdeviceptr,
    page_table_i32: CUdeviceptr,
    pos_ptr: CUdeviceptr,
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
        0,
        pos_ptr,
        tokens,
        n_kv_heads,
        head_dim,
    )
}

/// Device-position variant of `paged_softmax_attention_bf16` reading `past_len` from `pos_ptr` (`i32*`).
#[allow(clippy::too_many_arguments)]
pub fn paged_softmax_attention_bf16_pos_dev(
    cache: &KernelCache,
    ctx: &CudaContext,
    stream: &CudaStream,
    q: CUdeviceptr,
    k_cache: CUdeviceptr,
    v_cache: CUdeviceptr,
    page_table_i32: CUdeviceptr,
    out: CUdeviceptr,
    q_tokens: usize,
    pos_ptr: CUdeviceptr,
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
        0,
        pos_ptr,
        n_heads,
        n_kv_heads,
        head_dim,
        scale,
        sliding_window,
        sink_logits,
    )
}

/// Device-position variant of `paged_softmax_attention_bf16_splitk` reading `past_len` from `pos_ptr`.
#[allow(clippy::too_many_arguments)]
pub fn paged_softmax_attention_bf16_splitk_pos_dev(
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
    pos_ptr: CUdeviceptr,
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
        0,
        pos_ptr,
        n_heads,
        n_kv_heads,
        head_dim,
        scale,
        sliding_window,
        sink_logits,
        num_splits,
    )
}

/// Device-position variant of `kv_cache_append_quant` reading `start_pos` from `pos_ptr` (`i32*`).
#[allow(clippy::too_many_arguments)]
pub fn kv_cache_append_quant_pos_dev(
    cache: &KernelCache,
    ctx: &CudaContext,
    stream: &CudaStream,
    storage: KvCacheStorage,
    k_in: CUdeviceptr,
    v_in: CUdeviceptr,
    planes: PagedKvPlanes,
    page_table_i32: CUdeviceptr,
    pos_ptr: CUdeviceptr,
    tokens: usize,
    n_kv_heads: usize,
    head_dim: usize,
) -> OpsResult<()> {
    kv_cache_append_quant_impl(
        cache,
        ctx,
        stream,
        storage,
        k_in,
        v_in,
        planes,
        page_table_i32,
        0,
        pos_ptr,
        tokens,
        n_kv_heads,
        head_dim,
    )
}

/// Device-position variant of `paged_softmax_attention_quant` reading `past_len` from `pos_ptr` (`i32*`).
#[allow(clippy::too_many_arguments)]
pub fn paged_softmax_attention_quant_pos_dev(
    cache: &KernelCache,
    ctx: &CudaContext,
    stream: &CudaStream,
    storage: KvCacheStorage,
    q: CUdeviceptr,
    planes: PagedKvPlanes,
    page_table_i32: CUdeviceptr,
    out: CUdeviceptr,
    q_tokens: usize,
    pos_ptr: CUdeviceptr,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    scale: f32,
    sliding_window: usize,
    sink_logits: Option<CUdeviceptr>,
) -> OpsResult<()> {
    paged_softmax_attention_quant_impl(
        cache,
        ctx,
        stream,
        storage,
        q,
        planes,
        page_table_i32,
        out,
        q_tokens,
        0,
        pos_ptr,
        n_heads,
        n_kv_heads,
        head_dim,
        scale,
        sliding_window,
        sink_logits,
    )
}

/// Device-position variant of `paged_softmax_attention_quant_splitk` reading `past_len` from `pos_ptr`.
#[allow(clippy::too_many_arguments)]
pub fn paged_softmax_attention_quant_splitk_pos_dev(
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
    pos_ptr: CUdeviceptr,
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
        0,
        pos_ptr,
        n_heads,
        n_kv_heads,
        head_dim,
        scale,
        sliding_window,
        sink_logits,
        num_splits,
    )
}
