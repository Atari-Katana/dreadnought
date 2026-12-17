//! RAII GPU device memory and page-locked host memory allocations + transfers.

use std::ffi::c_void;
use std::ptr;

use super::device::CudaContext;
use super::driver::CudaDriver;
use super::ffi::{CU_MEMHOSTALLOC_DEVICEMAP, CUdeviceptr};
use super::stream::CudaStream;
use crate::error::{CoreError, CoreResult};

/// Owns a contiguous allocation in GPU device memory (`cuMemAlloc_v2`).
pub struct DeviceBuffer {
    ptr: CUdeviceptr,
    bytes: usize,
}

unsafe impl Send for DeviceBuffer {}
unsafe impl Sync for DeviceBuffer {}

impl DeviceBuffer {
    /// Allocates `bytes` on `ctx` (a zero-byte buffer holds a null device address).
    pub fn alloc(ctx: &CudaContext, bytes: usize) -> CoreResult<Self> {
        ctx.make_current()?;
        if bytes == 0 {
            return Ok(Self { ptr: 0, bytes: 0 });
        }
        let drv = CudaDriver::global()?;
        let mut ptr: CUdeviceptr = 0;
        let rc = unsafe { (drv.cu_mem_alloc)(&mut ptr, bytes) };
        drv.check(rc, "cuMemAlloc_v2")?;
        Ok(Self { ptr, bytes })
    }

    pub fn as_device_ptr(&self) -> CUdeviceptr {
        self.ptr
    }

    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// Zeroes the entire allocation synchronously.
    pub fn memset_zero(&mut self) -> CoreResult<()> {
        if self.bytes == 0 {
            return Ok(());
        }
        let drv = CudaDriver::global()?;
        let rc = unsafe { (drv.cu_memset_d8)(self.ptr, 0, self.bytes) };
        drv.check(rc, "cuMemsetD8_v2")?;
        let sync = unsafe { (drv.cu_stream_synchronize)(ptr::null_mut()) };
        drv.check(sync, "cuStreamSynchronize(0)")
    }

    /// Zeroes the entire allocation asynchronously on `stream`.
    pub fn memset_zero_async(&mut self, stream: &CudaStream) -> CoreResult<()> {
        if self.bytes == 0 {
            return Ok(());
        }
        let drv = CudaDriver::global()?;
        let rc = unsafe { (drv.cu_memset_d8_async)(self.ptr, 0, self.bytes, stream.raw()) };
        drv.check(rc, "cuMemsetD8Async")
    }

    /// Copies `src` synchronously from host memory to `self` at byte offset `0`.
    pub fn copy_from_host(&mut self, src: &[u8]) -> CoreResult<()> {
        if src.len() > self.bytes {
            return Err(CoreError::InvalidArgument(format!(
                "H2D copy ({} B) exceeds DeviceBuffer ({} B)",
                src.len(),
                self.bytes
            )));
        }
        if src.is_empty() {
            return Ok(());
        }
        let drv = CudaDriver::global()?;
        let rc =
            unsafe { (drv.cu_memcpy_h_to_d)(self.ptr, src.as_ptr().cast::<c_void>(), src.len()) };
        drv.check(rc, "cuMemcpyHtoD_v2")?;
        let sync = unsafe { (drv.cu_stream_synchronize)(ptr::null_mut()) };
        drv.check(sync, "cuStreamSynchronize(0)")
    }

    /// Copies `dst.len()` bytes synchronously from `self` to host slice `dst`.
    pub fn copy_to_host(&self, dst: &mut [u8]) -> CoreResult<()> {
        if dst.len() > self.bytes {
            return Err(CoreError::InvalidArgument(format!(
                "D2H copy ({} B) exceeds DeviceBuffer ({} B)",
                dst.len(),
                self.bytes
            )));
        }
        if dst.is_empty() {
            return Ok(());
        }
        let drv = CudaDriver::global()?;
        let rc = unsafe {
            (drv.cu_memcpy_d_to_h)(dst.as_mut_ptr().cast::<c_void>(), self.ptr, dst.len())
        };
        drv.check(rc, "cuMemcpyDtoH_v2")
    }

    /// Copies `src` asynchronously from host memory into `self` starting at `dst_offset` on `stream`.
    ///
    /// # Safety
    /// If `src` is not page-locked, the caller must keep it valid until `stream` completes.
    pub unsafe fn copy_from_host_at_async(
        &mut self,
        dst_offset: usize,
        src: &[u8],
        stream: &CudaStream,
    ) -> CoreResult<()> {
        let end = dst_offset
            .checked_add(src.len())
            .ok_or(CoreError::Overflow("async H2D dst_offset"))?;
        if end > self.bytes {
            return Err(CoreError::InvalidArgument(format!(
                "async H2D copy ({dst_offset} + {} B) exceeds DeviceBuffer ({} B)",
                src.len(),
                self.bytes
            )));
        }
        if src.is_empty() {
            return Ok(());
        }
        let drv = CudaDriver::global()?;
        let rc = unsafe {
            (drv.cu_memcpy_h_to_d_async)(
                self.ptr + dst_offset as u64,
                src.as_ptr().cast::<c_void>(),
                src.len(),
                stream.raw(),
            )
        };
        drv.check(rc, "cuMemcpyHtoDAsync_v2")
    }

    /// Copies `bytes` asynchronously from `src` pinned/host memory on `stream`.
    ///
    /// # Safety
    /// If `src` is not page-locked, the caller must keep it valid until `stream` completes.
    pub unsafe fn copy_from_host_async(
        &mut self,
        src: &[u8],
        stream: &CudaStream,
    ) -> CoreResult<()> {
        // SAFETY: Forwarded directly with `dst_offset = 0` to `copy_from_host_at_async`.
        unsafe { self.copy_from_host_at_async(0, src, stream) }
    }

    /// Copies `dst.len()` bytes asynchronously to host slice `dst` on `stream`.
    ///
    /// # Safety
    /// The caller must keep `dst` valid until `stream` synchronizes.
    pub unsafe fn copy_to_host_async(&self, dst: &mut [u8], stream: &CudaStream) -> CoreResult<()> {
        if dst.len() > self.bytes {
            return Err(CoreError::InvalidArgument(format!(
                "async D2H copy ({} B) exceeds DeviceBuffer ({} B)",
                dst.len(),
                self.bytes
            )));
        }
        if dst.is_empty() {
            return Ok(());
        }
        let drv = CudaDriver::global()?;
        let rc = unsafe {
            (drv.cu_memcpy_d_to_h_async)(
                dst.as_mut_ptr().cast::<c_void>(),
                self.ptr,
                dst.len(),
                stream.raw(),
            )
        };
        drv.check(rc, "cuMemcpyDtoHAsync_v2")
    }

    /// Copies `bytes` from `src` device buffer on `stream`.
    pub fn copy_from_device_async(
        &mut self,
        src: &DeviceBuffer,
        bytes: usize,
        stream: &CudaStream,
    ) -> CoreResult<()> {
        if bytes > self.bytes || bytes > src.bytes {
            return Err(CoreError::InvalidArgument(format!(
                "D2D copy ({bytes} B) exceeds buffer bounds (dst={}, src={})",
                self.bytes, src.bytes
            )));
        }
        if bytes == 0 {
            return Ok(());
        }
        let drv = CudaDriver::global()?;
        let rc = unsafe { (drv.cu_memcpy_d_to_d_async)(self.ptr, src.ptr, bytes, stream.raw()) };
        drv.check(rc, "cuMemcpyDtoDAsync_v2")
    }
}

impl Drop for DeviceBuffer {
    fn drop(&mut self) {
        if self.ptr != 0
            && let Ok(drv) = CudaDriver::global()
        {
            unsafe {
                (drv.cu_mem_free)(self.ptr);
            }
        }
    }
}

/// Owns a page-locked host allocation (`cuMemAllocHost_v2` or mapped `cuMemHostAlloc`).
pub struct PinnedHostBuffer {
    ptr: *mut u8,
    bytes: usize,
    device_ptr: CUdeviceptr,
}

unsafe impl Send for PinnedHostBuffer {}
unsafe impl Sync for PinnedHostBuffer {}

impl PinnedHostBuffer {
    /// Allocates `bytes` of page-locked host memory bound to `ctx`.
    pub fn alloc(ctx: &CudaContext, bytes: usize) -> CoreResult<Self> {
        ctx.make_current()?;
        if bytes == 0 {
            return Ok(Self {
                ptr: ptr::null_mut(),
                bytes: 0,
                device_ptr: 0,
            });
        }
        let drv = CudaDriver::global()?;
        let mut raw: *mut c_void = ptr::null_mut();
        let rc = unsafe { (drv.cu_mem_alloc_host)(&mut raw, bytes) };
        drv.check(rc, "cuMemAllocHost_v2")?;
        // Zero-initialize so safe `as_slice()` never observes uninitialized host memory.
        // SAFETY: `cuMemAllocHost_v2` returned a valid host allocation of `bytes`.
        unsafe { ptr::write_bytes(raw.cast::<u8>(), 0, bytes) };
        Ok(Self {
            ptr: raw.cast::<u8>(),
            bytes,
            device_ptr: 0,
        })
    }

    /// Allocates `bytes` of zero-copy device-mapped page-locked host memory (`CU_MEMHOSTALLOC_DEVICEMAP`).
    pub fn alloc_mapped(ctx: &CudaContext, bytes: usize) -> CoreResult<Self> {
        ctx.make_current()?;
        if bytes == 0 {
            return Ok(Self {
                ptr: ptr::null_mut(),
                bytes: 0,
                device_ptr: 0,
            });
        }
        let drv = CudaDriver::global()?;
        let mut raw: *mut c_void = ptr::null_mut();
        let rc = unsafe { (drv.cu_mem_host_alloc)(&mut raw, bytes, CU_MEMHOSTALLOC_DEVICEMAP) };
        drv.check(rc, "cuMemHostAlloc")?;
        let mut dptr: CUdeviceptr = 0;
        let rc_dp = unsafe { (drv.cu_mem_host_get_device_pointer)(&mut dptr, raw, 0) };
        if let Err(err) = drv.check(rc_dp, "cuMemHostGetDevicePointer_v2") {
            // SAFETY: `cuMemHostAlloc` succeeded and owns `raw`.
            unsafe { (drv.cu_mem_free_host)(raw) };
            return Err(err);
        }
        // SAFETY: `cuMemHostAlloc` returned a valid host allocation of `bytes`.
        unsafe { ptr::write_bytes(raw.cast::<u8>(), 0, bytes) };
        Ok(Self {
            ptr: raw.cast::<u8>(),
            bytes,
            device_ptr: dptr,
        })
    }

    pub fn device_ptr(&self) -> CUdeviceptr {
        self.device_ptr
    }

    pub fn bytes(&self) -> usize {
        self.bytes
    }

    pub fn as_slice(&self) -> &[u8] {
        if self.bytes == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.ptr, self.bytes) }
        }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        if self.bytes == 0 {
            &mut []
        } else {
            unsafe { std::slice::from_raw_parts_mut(self.ptr, self.bytes) }
        }
    }
}

impl Drop for PinnedHostBuffer {
    fn drop(&mut self) {
        if !self.ptr.is_null()
            && let Ok(drv) = CudaDriver::global()
        {
            unsafe {
                (drv.cu_mem_free_host)(self.ptr.cast::<c_void>());
            }
        }
    }
}
