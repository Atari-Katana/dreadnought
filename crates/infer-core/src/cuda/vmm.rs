//! CUDA Virtual Memory Management (`cuMemCreate` / `cuMemMap`) elastic arena.
//!
//! Reserves a fixed virtual address span and dynamically backs/unbacks physical
//! chunks without moving the base pointer or page IDs (used for elastic KV and
//! evictable expert frame pools).

use super::device::CudaContext;
use super::driver::CudaDriver;
use super::ffi::*;
use crate::error::{CoreError, CoreResult};

/// Returns the active CUDA VMM physical allocation granularity for `ctx`.
pub fn vmm_granularity(ctx: &CudaContext) -> CoreResult<usize> {
    if !ctx.info().vmm_supported {
        return Err(CoreError::InvalidArgument(
            "device does not support CUDA virtual memory management".into(),
        ));
    }
    let drv = CudaDriver::global()?;
    let prop = device_alloc_prop(ctx.ordinal());
    let mode = if crate::tuning::active_tuning()
        .core
        .vmm_use_recommended_granularity
    {
        CU_MEM_ALLOC_GRANULARITY_RECOMMENDED
    } else {
        CU_MEM_ALLOC_GRANULARITY_MINIMUM
    };
    let mut gran = 0usize;
    let rc = unsafe { (drv.cu_mem_get_allocation_granularity)(&mut gran, &prop, mode) };
    drv.check(rc, "cuMemGetAllocationGranularity")?;
    Ok(gran)
}

fn device_alloc_prop(ordinal: i32) -> CUmemAllocationProp {
    CUmemAllocationProp {
        type_: CU_MEM_ALLOCATION_TYPE_PINNED,
        requested_handle_types: 0,
        location: CUmemLocation {
            type_: CU_MEM_LOCATION_TYPE_DEVICE,
            id: ordinal,
        },
        win32_handle_meta_data: std::ptr::null_mut(),
        alloc_flags: CUmemAllocationPropAllocFlags::default(),
    }
}

/// Elastic device-memory region backed by discrete VMM physical chunks.
pub struct VmmArena {
    ordinal: i32,
    base_va: CUdeviceptr,
    reserved_bytes: usize,
    granularity: usize,
    mapped_chunks: Vec<(usize, CUmemGenericAllocationHandle)>,
}

unsafe impl Send for VmmArena {}
unsafe impl Sync for VmmArena {}

impl VmmArena {
    /// Reserves `min_bytes` rounded up to VMM granularity.
    pub fn reserve(ctx: &CudaContext, min_bytes: usize) -> CoreResult<Self> {
        ctx.make_current()?;
        let gran = vmm_granularity(ctx)?;
        let reserved = min_bytes.max(gran).div_ceil(gran) * gran;
        let drv = CudaDriver::global()?;
        let mut base_va: CUdeviceptr = 0;
        let rc = unsafe { (drv.cu_mem_address_reserve)(&mut base_va, reserved, gran, 0, 0) };
        drv.check(rc, "cuMemAddressReserve")?;
        Ok(Self {
            ordinal: ctx.ordinal(),
            base_va,
            reserved_bytes: reserved,
            granularity: gran,
            mapped_chunks: Vec::new(),
        })
    }

    pub fn base_ptr(&self) -> CUdeviceptr {
        self.base_va
    }

    pub fn reserved_bytes(&self) -> usize {
        self.reserved_bytes
    }

    pub fn granularity(&self) -> usize {
        self.granularity
    }

    pub fn backed_bytes(&self) -> usize {
        self.mapped_chunks.iter().map(|(sz, _)| *sz).sum()
    }

    /// Maps physical memory so at least `target_bytes` are backed from offset `0`.
    pub fn grow_to(&mut self, target_bytes: usize) -> CoreResult<()> {
        let aligned = target_bytes.div_ceil(self.granularity) * self.granularity;
        if aligned > self.reserved_bytes {
            return Err(CoreError::CapacityExhausted(format!(
                "VMM grow target {aligned} B exceeds reserved {} B",
                self.reserved_bytes
            )));
        }
        let mut current = self.backed_bytes();
        if aligned <= current {
            return Ok(());
        }
        let drv = CudaDriver::global()?;
        let prop = device_alloc_prop(self.ordinal);
        let access = CUmemAccessDesc {
            location: CUmemLocation {
                type_: CU_MEM_LOCATION_TYPE_DEVICE,
                id: self.ordinal,
            },
            flags: CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
        };
        let mult = crate::tuning::active_tuning()
            .core
            .vmm_chunk_granularity_mult
            .max(1);
        let max_chunk = self.granularity.saturating_mul(mult).max(self.granularity);
        while current < aligned {
            let chunk = (aligned - current).min(max_chunk);
            let mut handle: CUmemGenericAllocationHandle = 0;
            let rc = unsafe { (drv.cu_mem_create)(&mut handle, chunk, &prop, 0) };
            drv.check(rc, "cuMemCreate")?;

            let va = self.base_va + current as u64;
            if let Err(err) = drv.check(
                unsafe { (drv.cu_mem_map)(va, chunk, 0, handle, 0) },
                "cuMemMap",
            ) {
                unsafe { (drv.cu_mem_release)(handle) };
                return Err(err);
            }
            if let Err(err) = drv.check(
                unsafe { (drv.cu_mem_set_access)(va, chunk, &access, 1) },
                "cuMemSetAccess",
            ) {
                unsafe {
                    (drv.cu_mem_unmap)(va, chunk);
                    (drv.cu_mem_release)(handle);
                }
                return Err(err);
            }
            self.mapped_chunks.push((chunk, handle));
            current += chunk;
        }
        Ok(())
    }

    /// Releases tail VMM chunks until backed bytes are `<= target_bytes` (aligned up).
    pub fn shrink_to(&mut self, target_bytes: usize) -> CoreResult<()> {
        let floor = target_bytes.div_ceil(self.granularity) * self.granularity;
        let drv = CudaDriver::global()?;
        while self.backed_bytes() > floor {
            let Some((sz, handle)) = self.mapped_chunks.pop() else {
                break;
            };
            let va = self.base_va + self.backed_bytes() as u64;
            let rc = unsafe { (drv.cu_mem_unmap)(va, sz) };
            drv.check(rc, "cuMemUnmap")?;
            let rc = unsafe { (drv.cu_mem_release)(handle) };
            drv.check(rc, "cuMemRelease")?;
        }
        Ok(())
    }
}

impl Drop for VmmArena {
    fn drop(&mut self) {
        if let Ok(drv) = CudaDriver::global() {
            while let Some((sz, handle)) = self.mapped_chunks.pop() {
                let va = self.base_va + self.backed_bytes() as u64;
                unsafe {
                    (drv.cu_mem_unmap)(va, sz);
                    (drv.cu_mem_release)(handle);
                }
            }
            if self.base_va != 0 {
                unsafe {
                    (drv.cu_mem_address_free)(self.base_va, self.reserved_bytes);
                }
            }
        }
    }
}
