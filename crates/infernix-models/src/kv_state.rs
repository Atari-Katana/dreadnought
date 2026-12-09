//! Shared P=64 paged KV cache buffers and append+attend helper across attention models.

use infernix_core::cuda::{CUdeviceptr, CudaContext, CudaStream, DeviceBuffer};
use infernix_core::kv_format::PAGED_KV_PAGE_SIZE;
use infernix_ops::KernelCache;
use infernix_ops::attention_kv::{kv_cache_append_bf16, paged_softmax_attention_bf16};

use crate::error::{ModelError, ModelResult};

/// Per-layer physical paged KV backing for one active request sequence (`P = 64`).
pub struct PagedKvLayer {
    pub k_cache: DeviceBuffer,
    pub v_cache: DeviceBuffer,
    pub page_table_i32: DeviceBuffer,
    pub max_pages: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
}

impl PagedKvLayer {
    /// Allocates `max_pages` physical `P=64` pages for `(n_kv_heads, head_dim)` BF16 K and V.
    pub fn alloc(
        ctx: &CudaContext,
        max_seq_len: usize,
        n_kv_heads: usize,
        head_dim: usize,
    ) -> ModelResult<Self> {
        let max_pages = max_seq_len.div_ceil(PAGED_KV_PAGE_SIZE as usize).max(1);
        let plane_elems = max_pages * n_kv_heads * (PAGED_KV_PAGE_SIZE as usize) * head_dim;
        let mut k_cache = DeviceBuffer::alloc(ctx, plane_elems * 2)?;
        let mut v_cache = DeviceBuffer::alloc(ctx, plane_elems * 2)?;
        k_cache.memset_zero()?;
        v_cache.memset_zero()?;

        let pt: Vec<u8> = (0..max_pages as i32)
            .flat_map(|p| p.to_le_bytes())
            .collect();
        let mut page_table_i32 = DeviceBuffer::alloc(ctx, pt.len())?;
        page_table_i32.copy_from_host(&pt)?;
        Ok(Self {
            k_cache,
            v_cache,
            page_table_i32,
            max_pages,
            n_kv_heads,
            head_dim,
        })
    }

    pub fn reset(&mut self) -> ModelResult<()> {
        self.k_cache.memset_zero()?;
        self.v_cache.memset_zero()?;
        Ok(())
    }

    /// Appends `[tokens, n_kv_heads, head_dim]` K/V starting at `past_len`, then evaluates causal
    /// online-softmax GQA attention on `q[tokens, n_heads, head_dim]` -> `out`.
    #[allow(clippy::too_many_arguments)]
    pub fn append_and_attend(
        &mut self,
        cache: &KernelCache,
        ctx: &CudaContext,
        stream: &CudaStream,
        q_ptr: CUdeviceptr,
        k_ptr: CUdeviceptr,
        v_ptr: CUdeviceptr,
        out_ptr: CUdeviceptr,
        past_len: usize,
        tokens: usize,
        n_heads: usize,
        scale: f32,
        sliding_window: usize,
        sink_logits: Option<CUdeviceptr>,
    ) -> ModelResult<()> {
        let cap = self.max_pages * (PAGED_KV_PAGE_SIZE as usize);
        let end = past_len
            .checked_add(tokens)
            .ok_or_else(|| ModelError::InvalidInput("kv sequence length overflow".into()))?;
        if end > cap {
            return Err(ModelError::InvalidInput(format!(
                "kv sequence length {end} exceeds allocated capacity {cap}"
            )));
        }
        kv_cache_append_bf16(
            cache,
            ctx,
            stream,
            k_ptr,
            v_ptr,
            self.k_cache.as_device_ptr(),
            self.v_cache.as_device_ptr(),
            self.page_table_i32.as_device_ptr(),
            past_len,
            tokens,
            self.n_kv_heads,
            self.head_dim,
        )?;
        paged_softmax_attention_bf16(
            cache,
            ctx,
            stream,
            q_ptr,
            self.k_cache.as_device_ptr(),
            self.v_cache.as_device_ptr(),
            self.page_table_i32.as_device_ptr(),
            out_ptr,
            tokens,
            past_len,
            n_heads,
            self.n_kv_heads,
            self.head_dim,
            scale,
            sliding_window,
            sink_logits,
        )?;
        Ok(())
    }
}
