//! Host snapshot capture and restore across paged KV cache data and scale planes.

use infernix_core::dtype::dtype_size;
use infernix_core::kv_format::{KvCacheStorage, PAGED_KV_PAGE_SIZE, paged_kv_storage_layout};

use crate::error::{ModelError, ModelResult};
use crate::kv_state::PagedKvLayer;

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

impl KvLayerSnapshot {
    /// Returns total host-memory bytes retained by this layer's KV data and scale buffers.
    pub fn host_bytes(&self) -> u64 {
        (self.k_data.len() + self.v_data.len() + self.k_scales.len() + self.v_scales.len()) as u64
    }
}

/// Captures active KV data and scale pages up to `past_len` into host buffers.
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

/// Restores previously captured host KV data and scale planes into `kvs`.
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
