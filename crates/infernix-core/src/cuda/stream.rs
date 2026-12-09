//! RAII CUDA streams and events.

use std::ptr;

use super::device::CudaContext;
use super::driver::CudaDriver;
use super::ffi::*;
use crate::error::CoreResult;

/// Owns a non-blocking CUDA stream.
pub struct CudaStream {
    raw: CUstream,
}

unsafe impl Send for CudaStream {}
unsafe impl Sync for CudaStream {}

impl CudaStream {
    /// Creates a new non-blocking CUDA stream bound to `ctx`.
    pub fn new(ctx: &CudaContext) -> CoreResult<Self> {
        ctx.make_current()?;
        let drv = CudaDriver::global()?;
        let mut raw: CUstream = ptr::null_mut();
        let rc = unsafe { (drv.cu_stream_create)(&mut raw, CU_STREAM_NON_BLOCKING) };
        drv.check(rc, "cuStreamCreate")?;
        Ok(Self { raw })
    }

    pub fn raw(&self) -> CUstream {
        self.raw
    }

    /// Blocks the host until all operations enqueued on this stream complete.
    pub fn synchronize(&self) -> CoreResult<()> {
        let drv = CudaDriver::global()?;
        let rc = unsafe { (drv.cu_stream_synchronize)(self.raw) };
        drv.check(rc, "cuStreamSynchronize")
    }

    /// Makes future work on this stream wait on `event`.
    pub fn wait_event(&self, event: &CudaEvent) -> CoreResult<()> {
        let drv = CudaDriver::global()?;
        let rc = unsafe { (drv.cu_stream_wait_event)(self.raw, event.raw(), 0) };
        drv.check(rc, "cuStreamWaitEvent")
    }
}

impl Drop for CudaStream {
    fn drop(&mut self) {
        if !self.raw.is_null()
            && let Ok(drv) = CudaDriver::global()
        {
            unsafe {
                (drv.cu_stream_destroy)(self.raw);
            }
        }
    }
}

/// Owns a CUDA event (with optional timing).
pub struct CudaEvent {
    raw: CUevent,
}

unsafe impl Send for CudaEvent {}
unsafe impl Sync for CudaEvent {}

impl CudaEvent {
    /// Creates a CUDA event (`timing = false` disables timing overhead).
    pub fn new(ctx: &CudaContext, timing: bool) -> CoreResult<Self> {
        ctx.make_current()?;
        let drv = CudaDriver::global()?;
        let mut raw: CUevent = ptr::null_mut();
        let flags = if timing { 0 } else { CU_EVENT_DISABLE_TIMING };
        let rc = unsafe { (drv.cu_event_create)(&mut raw, flags) };
        drv.check(rc, "cuEventCreate")?;
        Ok(Self { raw })
    }

    pub fn raw(&self) -> CUevent {
        self.raw
    }

    pub fn record(&self, stream: &CudaStream) -> CoreResult<()> {
        let drv = CudaDriver::global()?;
        let rc = unsafe { (drv.cu_event_record)(self.raw, stream.raw()) };
        drv.check(rc, "cuEventRecord")
    }

    pub fn synchronize(&self) -> CoreResult<()> {
        let drv = CudaDriver::global()?;
        let rc = unsafe { (drv.cu_event_synchronize)(self.raw) };
        drv.check(rc, "cuEventSynchronize")
    }

    /// Elapsed milliseconds between `start` and `self` (both must have timing enabled).
    pub fn elapsed_ms(&self, start: &CudaEvent) -> CoreResult<f32> {
        let drv = CudaDriver::global()?;
        let mut ms = 0.0f32;
        let rc = unsafe { (drv.cu_event_elapsed_time)(&mut ms, start.raw, self.raw) };
        drv.check(rc, "cuEventElapsedTime")?;
        Ok(ms)
    }
}

impl Drop for CudaEvent {
    fn drop(&mut self) {
        if !self.raw.is_null()
            && let Ok(drv) = CudaDriver::global()
        {
            unsafe {
                (drv.cu_event_destroy)(self.raw);
            }
        }
    }
}
