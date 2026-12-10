//! Shared P=64 paged KV cache buffers (all 8 codecs) and append+attend helper.

use infernix_core::cuda::{CUdeviceptr, CudaContext, CudaStream, DeviceBuffer};
use infernix_core::dtype::dtype_size;
use infernix_core::kv_format::{KvCacheStorage, PAGED_KV_PAGE_SIZE, paged_kv_storage_layout};
use infernix_ops::KernelCache;
use infernix_ops::attention_kv::{kv_cache_append_bf16, paged_softmax_attention_bf16};
use infernix_ops::kv_quant::{PagedKvPlanes, kv_cache_append_quant, paged_softmax_attention_quant};

use crate::error::{ModelError, ModelResult};

/// Active-page host snapshot of one paged KV layer across data and scale planes.
#[derive(Debug, Clone)]
pub struct KvLayerSnapshot {
    pub storage: KvCacheStorage,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub k_data: Vec<u8>,
    pub v_data: Vec<u8>,
    pub k_scales: Vec<u8>,
    pub v_scales: Vec<u8>,
}

/// Per-layer physical paged KV backing for one active request sequence (`P = 64`).
pub struct PagedKvLayer {
    pub storage: KvCacheStorage,
    pub k_cache: DeviceBuffer,
    pub v_cache: DeviceBuffer,
    pub k_scales: Option<DeviceBuffer>,
    pub v_scales: Option<DeviceBuffer>,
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
        if self.storage == KvCacheStorage::BFloat16 {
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
        } else {
            let planes = PagedKvPlanes {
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
            };
            kv_cache_append_quant(
                cache,
                ctx,
                stream,
                self.storage,
                k_ptr,
                v_ptr,
                planes,
                self.page_table_i32.as_device_ptr(),
                past_len,
                tokens,
                self.n_kv_heads,
                self.head_dim,
            )?;
            paged_softmax_attention_quant(
                cache,
                ctx,
                stream,
                self.storage,
                q_ptr,
                planes,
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
        }
        Ok(())
    }
}

pub fn capture_kv_layers(
    kvs: &[PagedKvLayer],
    past_len: usize,
) -> ModelResult<Vec<KvLayerSnapshot>> {
    let pgs = PAGED_KV_PAGE_SIZE as usize;
    let mut out = Vec::with_capacity(kvs.len());
    for l in kvs {
        let cap = l.max_pages * pgs;
        if past_len > cap {
            return Err(ModelError::InvalidInput(format!(
                "capture_kv_layers: past_len {past_len} exceeds capacity {cap}"
            )));
        }
        let pgs_n = if past_len == 0 {
            0
        } else {
            past_len.div_ceil(pgs)
        };
        let active_slots = pgs_n * l.n_kv_heads * pgs;
        let layout = paged_kv_storage_layout(l.storage, l.head_dim as i32)?;
        let k_bytes = active_slots
            * (layout.key.data_leading_extent as usize)
            * dtype_size(layout.key.data_dtype);
        let v_bytes = active_slots
            * (layout.value.data_leading_extent as usize)
            * dtype_size(layout.value.data_dtype);
        let (mut k_data, mut v_data) = (vec![0u8; k_bytes], vec![0u8; v_bytes]);
        if k_bytes > 0 {
            l.k_cache.copy_to_host(&mut k_data)?;
        }
        if v_bytes > 0 {
            l.v_cache.copy_to_host(&mut v_data)?;
        }
        let k_scales = if let Some(ks) = &l.k_scales {
            let bytes = active_slots
                * (layout.key.scale_leading_extent as usize)
                * dtype_size(layout.key.scale_dtype);
            let mut buf = vec![0u8; bytes];
            if bytes > 0 {
                ks.copy_to_host(&mut buf)?;
            }
            buf
        } else {
            Vec::new()
        };
        let v_scales = if let Some(vs) = &l.v_scales {
            let bytes = active_slots
                * (layout.value.scale_leading_extent as usize)
                * dtype_size(layout.value.scale_dtype);
            let mut buf = vec![0u8; bytes];
            if bytes > 0 {
                vs.copy_to_host(&mut buf)?;
            }
            buf
        } else {
            Vec::new()
        };
        out.push(KvLayerSnapshot {
            storage: l.storage,
            n_kv_heads: l.n_kv_heads,
            head_dim: l.head_dim,
            k_data,
            v_data,
            k_scales,
            v_scales,
        });
    }
    Ok(out)
}

pub fn restore_kv_layers(kvs: &mut [PagedKvLayer], src: &[KvLayerSnapshot]) -> ModelResult<()> {
    if kvs.len() != src.len() {
        return Err(ModelError::InvalidInput("KV layer count mismatch".into()));
    }
    for (dst, snap) in kvs.iter_mut().zip(src.iter()) {
        if snap.storage != dst.storage
            || snap.n_kv_heads != dst.n_kv_heads
            || snap.head_dim != dst.head_dim
        {
            return Err(ModelError::InvalidInput(format!(
                "KV snapshot geometry mismatch: snap=({:?},{},{}) dst=({:?},{},{})",
                snap.storage,
                snap.n_kv_heads,
                snap.head_dim,
                dst.storage,
                dst.n_kv_heads,
                dst.head_dim
            )));
        }
        if !snap.k_data.is_empty() {
            dst.k_cache.copy_from_host(&snap.k_data)?;
        }
        if !snap.v_data.is_empty() {
            dst.v_cache.copy_from_host(&snap.v_data)?;
        }
        if !snap.k_scales.is_empty() {
            let ks = dst.k_scales.as_mut().ok_or_else(|| {
                ModelError::InvalidInput("snapshot has k_scales for unscaled KV layer".into())
            })?;
            ks.copy_from_host(&snap.k_scales)?;
        }
        if !snap.v_scales.is_empty() {
            let vs = dst.v_scales.as_mut().ok_or_else(|| {
                ModelError::InvalidInput("snapshot has v_scales for unscaled KV layer".into())
            })?;
            vs.copy_from_host(&snap.v_scales)?;
        }
    }
    Ok(())
}
