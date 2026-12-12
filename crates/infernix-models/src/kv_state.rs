//! Shared P=64 paged KV cache buffers (all 8 codecs) and append+attend helper.

use infernix_core::cuda::{CUdeviceptr, CudaContext, CudaStream, DeviceBuffer};
use infernix_core::dtype::dtype_size;
use infernix_core::kv_format::{KvCacheStorage, PAGED_KV_PAGE_SIZE, paged_kv_storage_layout};
use infernix_ops::KernelCache;
use infernix_ops::kv_quant::PagedKvPlanes;

use crate::error::{ModelError, ModelResult};
use crate::kv_dispatch::dispatch_append_attend;
pub use crate::kv_snapshot::{KvLayerSnapshot, capture_kv_layers, restore_kv_layers};

/// Per-layer physical paged KV backing for one active request sequence (`P = 64`).
pub struct PagedKvLayer {
    pub storage: KvCacheStorage,
    pub k_cache: DeviceBuffer,
    pub v_cache: DeviceBuffer,
    pub k_scales: Option<DeviceBuffer>,
    pub v_scales: Option<DeviceBuffer>,
    pub page_table_i32: DeviceBuffer,
    splitk_scratch: Option<DeviceBuffer>,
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
        Self::alloc_with_storage(
            ctx,
            max_seq_len,
            n_kv_heads,
            head_dim,
            KvCacheStorage::BFloat16,
        )
    }

    /// Allocates `max_pages` physical `P=64` pages for `(n_kv_heads, head_dim)` with `storage`.
    pub fn alloc_with_storage(
        ctx: &CudaContext,
        max_seq_len: usize,
        n_kv_heads: usize,
        head_dim: usize,
        storage: KvCacheStorage,
    ) -> ModelResult<Self> {
        let hd_i32 = i32::try_from(head_dim)
            .map_err(|_| ModelError::InvalidInput("KV head_dim overflows i32".into()))?;
        let layout = paged_kv_storage_layout(storage, hd_i32)?;
        if n_kv_heads == 0 {
            return Err(ModelError::InvalidInput(
                "KV n_kv_heads must be positive".into(),
            ));
        }
        let max_pages = max_seq_len.div_ceil(PAGED_KV_PAGE_SIZE as usize).max(1);
        let slots_total = max_pages
            .checked_mul(n_kv_heads)
            .and_then(|v| v.checked_mul(PAGED_KV_PAGE_SIZE as usize))
            .ok_or_else(|| ModelError::InvalidInput("KV slots_total overflow".into()))?;

        let k_bytes = slots_total
            .checked_mul(layout.key.data_leading_extent as usize)
            .and_then(|v| v.checked_mul(dtype_size(layout.key.data_dtype)))
            .ok_or_else(|| ModelError::InvalidInput("KV k_bytes overflow".into()))?;
        let v_bytes = slots_total
            .checked_mul(layout.value.data_leading_extent as usize)
            .and_then(|v| v.checked_mul(dtype_size(layout.value.data_dtype)))
            .ok_or_else(|| ModelError::InvalidInput("KV v_bytes overflow".into()))?;
        let mut k_cache = DeviceBuffer::alloc(ctx, k_bytes)?;
        let mut v_cache = DeviceBuffer::alloc(ctx, v_bytes)?;
        k_cache.memset_zero()?;
        v_cache.memset_zero()?;

        let k_scales = if layout.key.has_scale() {
            let ks_bytes = slots_total
                .checked_mul(layout.key.scale_leading_extent as usize)
                .and_then(|v| v.checked_mul(dtype_size(layout.key.scale_dtype)))
                .ok_or_else(|| ModelError::InvalidInput("KV ks_bytes overflow".into()))?;
            let mut buf = DeviceBuffer::alloc(ctx, ks_bytes)?;
            buf.memset_zero()?;
            Some(buf)
        } else {
            None
        };
        let v_scales = if layout.value.has_scale() {
            let vs_bytes = slots_total
                .checked_mul(layout.value.scale_leading_extent as usize)
                .and_then(|v| v.checked_mul(dtype_size(layout.value.scale_dtype)))
                .ok_or_else(|| ModelError::InvalidInput("KV vs_bytes overflow".into()))?;
            let mut buf = DeviceBuffer::alloc(ctx, vs_bytes)?;
            buf.memset_zero()?;
            Some(buf)
        } else {
            None
        };

        let pt: Vec<u8> = (0..max_pages as i32)
            .flat_map(|p| p.to_le_bytes())
            .collect();
        let mut page_table_i32 = DeviceBuffer::alloc(ctx, pt.len())?;
        page_table_i32.copy_from_host(&pt)?;
        Ok(Self {
            storage,
            k_cache,
            v_cache,
            k_scales,
            v_scales,
            page_table_i32,
            splitk_scratch: None,
            max_pages,
            n_kv_heads,
            head_dim,
        })
    }

    pub fn reset(&mut self) -> ModelResult<()> {
        self.k_cache.memset_zero()?;
        self.v_cache.memset_zero()?;
        if let Some(ks) = &mut self.k_scales {
            ks.memset_zero()?;
        }
        if let Some(vs) = &mut self.v_scales {
            vs.memset_zero()?;
        }
        Ok(())
    }

    /// Computes the Split-K partition count bucket for `(tokens, effective_kv)`.
    pub fn choose_splitk_splits(tokens: usize, effective_kv: usize) -> usize {
        if tokens <= 4 && effective_kv >= 128 {
            if effective_kv >= 2048 {
                16
            } else if effective_kv >= 512 {
                8
            } else {
                4
            }
        } else {
            1
        }
    }

    /// Ensures the internal Split-K FP32 partial buffer fits `(tokens, n_heads, num_splits)`.
    pub fn ensure_splitk_scratch(
        &mut self,
        ctx: &CudaContext,
        tokens: usize,
        n_heads: usize,
        num_splits: usize,
    ) -> ModelResult<CUdeviceptr> {
        if num_splits <= 1 {
            return Ok(0);
        }
        let need_bytes = tokens
            .checked_mul(n_heads)
            .and_then(|v| v.checked_mul(num_splits))
            .and_then(|v| v.checked_mul(self.head_dim + 2))
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| ModelError::InvalidInput("splitk scratch size overflow".into()))?;
        if self
            .splitk_scratch
            .as_ref()
            .is_none_or(|b| b.bytes() < need_bytes)
        {
            self.splitk_scratch = Some(DeviceBuffer::alloc(ctx, need_bytes)?);
        }
        Ok(self
            .splitk_scratch
            .as_ref()
            .map_or(0, DeviceBuffer::as_device_ptr))
    }

    pub(crate) fn planes(&self) -> PagedKvPlanes {
        PagedKvPlanes {
            k_data: self.k_cache.as_device_ptr(),
            v_data: self.v_cache.as_device_ptr(),
            k_scale: self
                .k_scales
                .as_ref()
                .map_or(0, DeviceBuffer::as_device_ptr),
            v_scale: self
                .v_scales
                .as_ref()
                .map_or(0, DeviceBuffer::as_device_ptr),
        }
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
        let eff_kv = if sliding_window > 0 {
            end.min(sliding_window)
        } else {
            end
        };
        let num_splits = Self::choose_splitk_splits(tokens, eff_kv);
        let partial_ptr = self.ensure_splitk_scratch(ctx, tokens, n_heads, num_splits)?;
        dispatch_append_attend(
            self,
            cache,
            ctx,
            stream,
            q_ptr,
            k_ptr,
            v_ptr,
            out_ptr,
            past_len,
            None,
            tokens,
            n_heads,
            scale,
            sliding_window,
            sink_logits,
            num_splits,
            partial_ptr,
        )
    }

    /// Graph-capturable variant reading `past_len` from `pos_ptr` (`i32*`) with pre-sized `num_splits`.
    #[allow(clippy::too_many_arguments)]
    pub fn append_and_attend_pos_dev(
        &mut self,
        cache: &KernelCache,
        ctx: &CudaContext,
        stream: &CudaStream,
        q_ptr: CUdeviceptr,
        k_ptr: CUdeviceptr,
        v_ptr: CUdeviceptr,
        out_ptr: CUdeviceptr,
        pos_ptr: CUdeviceptr,
        tokens: usize,
        n_heads: usize,
        scale: f32,
        sliding_window: usize,
        sink_logits: Option<CUdeviceptr>,
        num_splits: usize,
    ) -> ModelResult<()> {
        let partial_ptr = self.ensure_splitk_scratch(ctx, tokens, n_heads, num_splits)?;
        dispatch_append_attend(
            self,
            cache,
            ctx,
            stream,
            q_ptr,
            k_ptr,
            v_ptr,
            out_ptr,
            0,
            Some(pos_ptr),
            tokens,
            n_heads,
            scale,
            sliding_window,
            sink_logits,
            num_splits,
            partial_ptr,
        )
    }
}
