//! CUDA Graph capture, instantiation, and launch.

use std::ptr;

use super::driver::CudaDriver;
use super::ffi::*;
use super::stream::CudaStream;
use crate::error::{CoreError, CoreResult};

/// Captured CUDA graph template (`CUgraph`).
pub struct CudaGraph {
    raw: CUgraph,
}

unsafe impl Send for CudaGraph {}
unsafe impl Sync for CudaGraph {}

impl CudaGraph {
    /// Captures all stream work produced by `body` into a `CudaGraph`.
    pub fn capture<F>(stream: &CudaStream, body: F) -> CoreResult<Self>
    where
        F: FnOnce(&CudaStream) -> CoreResult<()>,
    {
        let drv = CudaDriver::global()?;
        let rc = unsafe {
            (drv.cu_stream_begin_capture)(stream.raw(), CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
        };
        drv.check(rc, "cuStreamBeginCapture_v2")?;

        let body_res = body(stream);
        let mut raw: CUgraph = ptr::null_mut();
        let end_rc = unsafe { (drv.cu_stream_end_capture)(stream.raw(), &mut raw) };

        if let Err(err) = body_res {
            if !raw.is_null() {
                unsafe { (drv.cu_graph_destroy)(raw) };
            }
            return Err(err);
        }
        drv.check(end_rc, "cuStreamEndCapture")?;
        Ok(Self { raw })
    }

    /// Instantiates an executable `CudaGraphExec`.
    pub fn instantiate(&self) -> CoreResult<CudaGraphExec> {
        let drv = CudaDriver::global()?;
        let mut exec: CUgraphExec = ptr::null_mut();
        let rc = unsafe { (drv.cu_graph_instantiate)(&mut exec, self.raw, 0) };
        if rc == CUDA_ERROR_OUT_OF_MEMORY {
            return Err(CoreError::GraphMemoryExhausted {
                op: "cuGraphInstantiateWithFlags",
                detail: drv.describe_error(rc),
            });
        }
        drv.check(rc, "cuGraphInstantiateWithFlags")?;
        Ok(CudaGraphExec { raw: exec })
    }
}

impl Drop for CudaGraph {
    fn drop(&mut self) {
        if !self.raw.is_null()
            && let Ok(drv) = CudaDriver::global()
        {
            unsafe {
                (drv.cu_graph_destroy)(self.raw);
            }
        }
    }
}

/// Executable instantiated CUDA graph (`CUgraphExec`).
pub struct CudaGraphExec {
    raw: CUgraphExec,
}

unsafe impl Send for CudaGraphExec {}
unsafe impl Sync for CudaGraphExec {}

impl CudaGraphExec {
    /// Launches the instantiated graph on `stream`.
    pub fn launch(&self, stream: &CudaStream) -> CoreResult<()> {
        let drv = CudaDriver::global()?;
        let rc = unsafe { (drv.cu_graph_launch)(self.raw, stream.raw()) };
        drv.check(rc, "cuGraphLaunch")
    }
}

impl Drop for CudaGraphExec {
    fn drop(&mut self) {
        if !self.raw.is_null()
            && let Ok(drv) = CudaDriver::global()
        {
            unsafe {
                (drv.cu_graph_exec_destroy)(self.raw);
            }
        }
    }
}
