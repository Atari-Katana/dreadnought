//! Race-free GPU staged slot compaction and Sink/Register KV eviction for [`PagedKvLayer`].

use infernix_core::cuda::{CudaContext, CudaStream, DeviceBuffer};
use infernix_core::dtype::dtype_size;
use infernix_core::kv_format::{PAGED_KV_PAGE_SIZE, paged_kv_storage_layout};
use infernix_ops::KernelCache;
use infernix_ops::beacon_attn::{kv_cache_stage_read_bytes, kv_cache_stage_write_bytes};

use crate::error::{ModelError, ModelResult};
use crate::kv_state::PagedKvLayer;

impl PagedKvLayer {
    /// Returns total logical KV token slots allocated across `max_pages`.
    #[must_use]
    pub const fn max_slots(&self) -> usize {
        self.max_pages * (PAGED_KV_PAGE_SIZE as usize)
    }

    /// Compacts `count` contiguous KV slots from `[src_start..src_start+count)` to
    /// `[dst_start..dst_start+count)` safely across arbitrary overlaps and storage codecs.
    #[allow(clippy::too_many_arguments)]
    pub fn compact_slots(
        &self,
        cache: &KernelCache,
        ctx: &CudaContext,
        stream: &CudaStream,
        src_start: usize,
        dst_start: usize,
        count: usize,
    ) -> ModelResult<()> {
        if count == 0 || src_start == dst_start {
            return Ok(());
        }
        let max_slots = self.max_slots();
        let src_end = src_start
            .checked_add(count)
            .ok_or_else(|| ModelError::InvalidInput("compact_slots src overflow".into()))?;
        let dst_end = dst_start
            .checked_add(count)
            .ok_or_else(|| ModelError::InvalidInput("compact_slots dst overflow".into()))?;
        if src_end > max_slots || dst_end > max_slots {
            return Err(ModelError::InvalidInput(format!(
                "compact_slots span [{src_start}..{src_end}) -> [{dst_start}..{dst_end}) exceeds max_slots={max_slots}"
            )));
        }

        let layout = paged_kv_storage_layout(self.storage, self.head_dim as i32)?;
        let k_data_stride =
            (layout.key.data_leading_extent as usize) * dtype_size(layout.key.data_dtype);
        let v_data_stride =
            (layout.value.data_leading_extent as usize) * dtype_size(layout.value.data_dtype);
        let k_scale_stride =
            (layout.key.scale_leading_extent as usize) * dtype_size(layout.key.scale_dtype);
        let v_scale_stride =
            (layout.value.scale_leading_extent as usize) * dtype_size(layout.value.scale_dtype);

        let max_stride = k_data_stride
            .max(v_data_stride)
            .max(k_scale_stride)
            .max(v_scale_stride);
        let stage_bytes = count
            .checked_mul(self.n_kv_heads)
            .and_then(|v| v.checked_mul(max_stride))
            .ok_or_else(|| ModelError::InvalidInput("compact_slots stage overflow".into()))?;
        let stage = DeviceBuffer::alloc(ctx, stage_bytes)?;
        let pt_ptr = self.page_table_i32.as_device_ptr();

        let copy_plane = |plane_ptr: u64, stride: usize| -> ModelResult<()> {
            if stride == 0 || plane_ptr == 0 {
                return Ok(());
            }
            kv_cache_stage_read_bytes(
                cache,
                ctx,
                stream,
                plane_ptr,
                pt_ptr,
                stage.as_device_ptr(),
                src_start,
                count,
                self.n_kv_heads,
                stride,
            )?;
            kv_cache_stage_write_bytes(
                cache,
                ctx,
                stream,
                stage.as_device_ptr(),
                pt_ptr,
                plane_ptr,
                dst_start,
                count,
                self.n_kv_heads,
                stride,
            )?;
            Ok(())
        };

        copy_plane(self.k_cache.as_device_ptr(), k_data_stride)?;
        copy_plane(self.v_cache.as_device_ptr(), v_data_stride)?;
        if let Some(ref ks) = self.k_scales {
            copy_plane(ks.as_device_ptr(), k_scale_stride)?;
        }
        if let Some(ref vs) = self.v_scales {
            copy_plane(vs.as_device_ptr(), v_scale_stride)?;
        }
        Ok(())
    }

    /// Evicts middle KV slots via Sink/Register + Sliding Window retention, preserving `[0..sink_tokens)`
    /// and the newest `keep_recent` slots ending at `current_len`. Returns the new retained physical length.
    #[allow(clippy::too_many_arguments)]
    pub fn evict_with_sink(
        &self,
        cache: &KernelCache,
        ctx: &CudaContext,
        stream: &CudaStream,
        current_len: usize,
        sink_tokens: usize,
        keep_recent: usize,
    ) -> ModelResult<usize> {
        let retained_cap = sink_tokens
            .checked_add(keep_recent)
            .ok_or_else(|| ModelError::InvalidInput("sink+window capacity overflow".into()))?;
        if retained_cap == 0 {
            return Err(ModelError::InvalidInput(
                "evict_with_sink requires sink_tokens + keep_recent > 0".into(),
            ));
        }
        if current_len <= retained_cap {
            return Ok(current_len);
        }
        if keep_recent > 0 {
            let src_start = current_len - keep_recent;
            self.compact_slots(cache, ctx, stream, src_start, sink_tokens, keep_recent)?;
        }
        Ok(retained_cap)
    }
}
