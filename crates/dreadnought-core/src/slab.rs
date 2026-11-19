use crate::error::{DreadnoughtError, Result};
use crate::tensor::{DType, DeviceSliceView};
use parking_lot::Mutex;
use smallvec::SmallVec;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

/// Strongly-typed 32-bit physical page handle passed into PagedAttention block tables.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PageId(pub u32);

/// Stack-friendly page table for a sequence (up to 32 pages = 512 tokens inline on stack).
pub type BlockTable = SmallVec<[PageId; 32]>;

#[derive(Debug, Clone, Copy)]
pub struct KvSlabGeometry {
    pub num_pages: usize,
    pub tokens_per_page: usize, // Typically 16 tokens/page for FlashInfer/CubeCL parity
    pub num_layers: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub dtype: DType,
}

impl KvSlabGeometry {
    /// Bytes consumed by a single physical KV page across ALL transformer layers (both K and V).
    #[inline]
    pub const fn bytes_per_page(&self) -> usize {
        2 * self.num_layers
            * self.tokens_per_page
            * self.num_kv_heads
            * self.head_dim
            * self.dtype.element_size_bytes()
    }

    #[inline]
    pub const fn total_vram_bytes(&self) -> usize {
        self.num_pages * self.bytes_per_page()
    }
}

/// Metadata tracked on the CPU per physical VRAM page.
pub struct PageMeta {
    pub ref_count: AtomicU32,
    pub last_access_tick: AtomicU64,
    pub pinned: AtomicBool,
}

impl PageMeta {
    fn new() -> Self {
        Self {
            ref_count: AtomicU32::new(0),
            last_access_tick: AtomicU64::new(0),
            pinned: AtomicBool::new(false),
        }
    }
}

/// Relocation descriptor produced during the 180-second Warden defragmentation pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PageRelocation {
    pub src_page: PageId,
    pub dst_page: PageId,
    pub src_device_ptr: u64,
    pub dst_device_ptr: u64,
    pub byte_len: usize,
}

pub struct KvSlabAllocator {
    geometry: KvSlabGeometry,
    base_device_ptr: u64,
    page_stride_bytes: usize,
    meta: Box<[PageMeta]>,
    /// Free-list sorted in reverse so `pop()` always yields the lowest physical PageId first,
    /// keeping active KV memory tightly packed in lower VRAM addresses.
    free_list: Mutex<Vec<PageId>>,
    clock_tick: AtomicU64,
    _host_backing: Vec<u8>,
}

impl KvSlabAllocator {
    /// Allocates a contiguous host-backed mock arena (used for fast CPU unit tests & CI).
    pub fn new_host_mock(geometry: KvSlabGeometry) -> Self {
        let total_bytes = geometry.total_vram_bytes();
        let backing = vec![0u8; total_bytes];
        let base_ptr = backing.as_ptr() as u64;
        Self::from_raw_parts(geometry, base_ptr, backing)
    }

    /// Wraps a pre-allocated contiguous `cudarc::driver::CudaSlice<u8>` base device pointer.
    ///
    /// # Safety
    /// Caller must ensure `base_device_ptr` points to a valid contiguous allocation of at least
    /// `geometry.total_vram_bytes()` bytes that outlives this allocator.
    pub unsafe fn from_device_ptr(geometry: KvSlabGeometry, base_device_ptr: u64) -> Self {
        Self::from_raw_parts(geometry, base_device_ptr, Vec::new())
    }

    fn from_raw_parts(
        geometry: KvSlabGeometry,
        base_device_ptr: u64,
        host_backing: Vec<u8>,
    ) -> Self {
        let meta: Vec<PageMeta> = (0..geometry.num_pages).map(|_| PageMeta::new()).collect();
        // Reverse order so `.pop()` hands out PageId(0), PageId(1), ...
        let free_list: Vec<PageId> = (0..geometry.num_pages as u32).rev().map(PageId).collect();
        Self {
            geometry,
            base_device_ptr,
            page_stride_bytes: geometry.bytes_per_page(),
            meta: meta.into_boxed_slice(),
            free_list: Mutex::new(free_list),
            clock_tick: AtomicU64::new(1),
            _host_backing: host_backing,
        }
    }

    #[inline]
    pub fn geometry(&self) -> KvSlabGeometry {
        self.geometry
    }

    #[inline]
    pub fn free_page_count(&self) -> usize {
        self.free_list.lock().len()
    }

    #[inline]
    pub fn utilization_ratio(&self) -> f32 {
        let free = self.free_page_count();
        1.0 - (free as f32 / self.geometry.num_pages as f32)
    }

    /// Batch-allocates `count` physical KV pages atomically (all-or-nothing).
    pub fn alloc_pages(&self, count: usize) -> Result<BlockTable> {
        if count == 0 {
            return Ok(BlockTable::new());
        }
        let mut free = self.free_list.lock();
        if free.len() < count {
            return Err(DreadnoughtError::SlabOutOfMemory {
                requested: count,
                available: free.len(),
            });
        }
        let tick = self.clock_tick.fetch_add(1, Ordering::Relaxed);
        let mut out = BlockTable::with_capacity(count);
        for _ in 0..count {
            let page = free.pop().expect("checked length above");
            let meta = &self.meta[page.0 as usize];
            meta.ref_count.store(1, Ordering::Release);
            meta.last_access_tick.store(tick, Ordering::Relaxed);
            meta.pinned.store(false, Ordering::Relaxed);
            out.push(page);
        }
        Ok(out)
    }

    /// Increments ref-count for RadixAttention prefix sharing or speculative tree branching.
    #[inline]
    pub fn retain_page(&self, page: PageId) -> Result<u32> {
        let meta = self.page_meta(page)?;
        let tick = self.clock_tick.fetch_add(1, Ordering::Relaxed);
        meta.last_access_tick.store(tick, Ordering::Relaxed);
        let prev = meta.ref_count.fetch_add(1, Ordering::AcqRel);
        if prev == 0 {
            meta.ref_count.store(0, Ordering::Release);
            return Err(DreadnoughtError::PageRefUnderflow(page.0));
        }
        Ok(prev + 1)
    }

    /// Decrements ref-count; returns `Ok(true)` if the page hit 0 refs and returned to the free pool.
    pub fn release_page(&self, page: PageId) -> Result<bool> {
        let meta = self.page_meta(page)?;
        let mut current = meta.ref_count.load(Ordering::Acquire);
        loop {
            if current == 0 {
                return Err(DreadnoughtError::PageRefUnderflow(page.0));
            }
            match meta.ref_count.compare_exchange_weak(
                current,
                current - 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    if current == 1 {
                        meta.pinned.store(false, Ordering::Release);
                        let mut free = self.free_list.lock();
                        // Maintain reverse-sorted invariant so lowest PageIds stay preferred
                        let pos = free
                            .binary_search_by(|probe| page.cmp(probe))
                            .unwrap_or_else(|e| e);
                        free.insert(pos, page);
                        return Ok(true);
                    }
                    return Ok(false);
                }
                Err(actual) => current = actual,
            }
        }
    }

    /// Pins a high-frequency system prefix page so LRU eviction skips it.
    #[inline]
    pub fn set_pinned(&self, page: PageId, pinned: bool) -> Result<()> {
        let meta = self.page_meta(page)?;
        meta.pinned.store(pinned, Ordering::Release);
        Ok(())
    }

    /// Computes exact VRAM slice address for a specific `(page, layer, is_value)` tensor block.
    #[inline]
    pub fn layer_kv_slice(
        &self,
        page: PageId,
        layer_idx: usize,
        is_value: bool,
    ) -> Result<DeviceSliceView> {
        let _ = self.page_meta(page)?;
        let single_plane_bytes = self.geometry.tokens_per_page
            * self.geometry.num_kv_heads
            * self.geometry.head_dim
            * self.geometry.dtype.element_size_bytes();
        let page_offset = (page.0 as usize) * self.page_stride_bytes;
        let layer_offset = layer_idx * (2 * single_plane_bytes);
        let kv_offset = if is_value { single_plane_bytes } else { 0 };
        Ok(DeviceSliceView {
            device_ptr: self.base_device_ptr + (page_offset + layer_offset + kv_offset) as u64,
            byte_len: single_plane_bytes,
            dtype: self.geometry.dtype,
        })
    }

    /// Builds a relocation plan for `dreadnought-warden` during the 180s idle maintenance window.
    /// Pairs fragmented high-address active pages with free low-address holes.
    pub fn plan_compaction(&self, max_moves: usize) -> Vec<PageRelocation> {
        let mut free = self.free_list.lock();
        if free.is_empty() || max_moves == 0 {
            return Vec::new();
        }
        // Collect active, unpinned pages with ref_count > 0 from the top of the arena downward
        let mut high_active: Vec<PageId> = (0..self.geometry.num_pages as u32)
            .rev()
            .filter_map(|idx| {
                let m = &self.meta[idx as usize];
                if m.ref_count.load(Ordering::Acquire) > 0 && !m.pinned.load(Ordering::Acquire) {
                    Some(PageId(idx))
                } else {
                    None
                }
            })
            .collect();

        let mut moves = Vec::new();
        // `free` is reverse-sorted: back of `free` holds the lowest physical PageIds
        while moves.len() < max_moves {
            let Some(&lowest_free) = free.last() else {
                break;
            };
            let Some(&highest_used) = high_active.first() else {
                break;
            };
            // Arena is already contiguous when lowest hole > highest active page
            if lowest_free.0 > highest_used.0 {
                break;
            }
            let dst_page = free.pop().unwrap();
            let src_page = high_active.remove(0);

            // Transfer metadata ownership from src_page -> dst_page
            let src_meta = &self.meta[src_page.0 as usize];
            let dst_meta = &self.meta[dst_page.0 as usize];
            let refs = src_meta.ref_count.swap(0, Ordering::AcqRel);
            let tick = src_meta.last_access_tick.load(Ordering::Relaxed);
            dst_meta.ref_count.store(refs, Ordering::Release);
            dst_meta.last_access_tick.store(tick, Ordering::Relaxed);
            dst_meta.pinned.store(false, Ordering::Release);

            // Return `src_page` to free list maintaining reverse-sorted order
            let pos = free
                .binary_search_by(|probe| src_page.cmp(probe))
                .unwrap_or_else(|e| e);
            free.insert(pos, src_page);

            moves.push(PageRelocation {
                src_page,
                dst_page,
                src_device_ptr: self.base_device_ptr
                    + (src_page.0 as usize * self.page_stride_bytes) as u64,
                dst_device_ptr: self.base_device_ptr
                    + (dst_page.0 as usize * self.page_stride_bytes) as u64,
                byte_len: self.page_stride_bytes,
            });
        }
        moves
    }

    #[inline]
    fn page_meta(&self, page: PageId) -> Result<&PageMeta> {
        self.meta
            .get(page.0 as usize)
            .ok_or(DreadnoughtError::InvalidPageId(
                page.0,
                self.geometry.num_pages,
            ))
    }
}
