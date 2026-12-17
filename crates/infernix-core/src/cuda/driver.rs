//! Dynamic loader for the CUDA Driver API (`libcuda.so.1` / `nvcuda.dll`).

use std::ffi::CStr;
use std::ptr;
use std::sync::OnceLock;

use libloading::Library;

use super::ffi::*;
use crate::error::{CoreError, CoreResult};

/// Loaded CUDA Driver API dispatch table.
pub struct CudaDriver {
    _lib: Library,
    pub cu_init: FnCuInit,
    pub cu_driver_get_version: FnCuDriverGetVersion,
    pub cu_get_error_name: FnCuGetErrorName,
    pub cu_get_error_string: FnCuGetErrorString,
    pub cu_device_get_count: FnCuDeviceGetCount,
    pub cu_device_get: FnCuDeviceGet,
    pub cu_device_get_name: FnCuDeviceGetName,
    pub cu_device_get_attribute: FnCuDeviceGetAttribute,
    pub cu_device_total_mem: FnCuDeviceTotalMemV2,
    pub cu_device_primary_ctx_retain: FnCuDevicePrimaryCtxRetain,
    pub cu_device_primary_ctx_release: FnCuDevicePrimaryCtxRelease,
    pub cu_ctx_set_current: FnCuCtxSetCurrent,
    pub cu_ctx_synchronize: FnCuCtxSynchronize,
    pub cu_mem_get_info: FnCuMemGetInfoV2,
    pub cu_mem_alloc: FnCuMemAllocV2,
    pub cu_mem_free: FnCuMemFreeV2,
    pub cu_mem_alloc_host: FnCuMemAllocHostV2,
    pub cu_mem_host_alloc: FnCuMemHostAlloc,
    pub cu_mem_host_get_device_pointer: FnCuMemHostGetDevicePointerV2,
    pub cu_mem_free_host: FnCuMemFreeHost,
    pub cu_memcpy_h_to_d: FnCuMemcpyHtoDV2,
    pub cu_memcpy_d_to_h: FnCuMemcpyDtoHV2,
    pub cu_memcpy_d_to_d: FnCuMemcpyDtoDV2,
    pub cu_memcpy_h_to_d_async: FnCuMemcpyHtoDAsyncV2,
    pub cu_memcpy_d_to_h_async: FnCuMemcpyDtoHAsyncV2,
    pub cu_memcpy_d_to_d_async: FnCuMemcpyDtoDAsyncV2,
    pub cu_memset_d8: FnCuMemsetD8V2,
    pub cu_memset_d8_async: FnCuMemsetD8Async,
    pub cu_stream_create: FnCuStreamCreate,
    pub cu_stream_destroy: FnCuStreamDestroyV2,
    pub cu_stream_synchronize: FnCuStreamSynchronize,
    pub cu_stream_wait_event: FnCuStreamWaitEvent,
    pub cu_event_create: FnCuEventCreate,
    pub cu_event_destroy: FnCuEventDestroyV2,
    pub cu_event_record: FnCuEventRecord,
    pub cu_event_synchronize: FnCuEventSynchronize,
    pub cu_event_elapsed_time: FnCuEventElapsedTime,
    pub cu_module_load_data_ex: FnCuModuleLoadDataEx,
    pub cu_module_unload: FnCuModuleUnload,
    pub cu_module_get_function: FnCuModuleGetFunction,
    pub cu_launch_kernel: FnCuLaunchKernel,
    pub cu_stream_begin_capture: FnCuStreamBeginCaptureV2,
    pub cu_stream_end_capture: FnCuStreamEndCapture,
    pub cu_graph_instantiate: FnCuGraphInstantiateWithFlags,
    pub cu_graph_launch: FnCuGraphLaunch,
    pub cu_graph_destroy: FnCuGraphDestroy,
    pub cu_graph_exec_destroy: FnCuGraphExecDestroy,
    pub cu_mem_address_reserve: FnCuMemAddressReserve,
    pub cu_mem_address_free: FnCuMemAddressFree,
    pub cu_mem_create: FnCuMemCreate,
    pub cu_mem_release: FnCuMemRelease,
    pub cu_mem_map: FnCuMemMap,
    pub cu_mem_unmap: FnCuMemUnmap,
    pub cu_mem_set_access: FnCuMemSetAccess,
    pub cu_mem_get_allocation_granularity: FnCuMemGetAllocationGranularity,
}

unsafe fn load_sym<T: Copy>(lib: &Library, name: &[u8]) -> CoreResult<T> {
    let sym = unsafe { lib.get::<T>(name) }.map_err(|e| CoreError::CudaUnavailable {
        library: cuda_lib_name(),
        detail: format!("symbol {:?}: {e}", String::from_utf8_lossy(name)),
    })?;
    Ok(*sym)
}

fn cuda_lib_name() -> &'static str {
    if cfg!(target_os = "windows") {
        "nvcuda.dll"
    } else {
        "libcuda.so.1"
    }
}

static DRIVER: OnceLock<Result<CudaDriver, String>> = OnceLock::new();

impl CudaDriver {
    /// Returns the process-wide initialized CUDA Driver API table.
    pub fn global() -> CoreResult<&'static CudaDriver> {
        let entry = DRIVER.get_or_init(|| Self::load_and_init().map_err(|e| e.to_string()));
        match entry {
            Ok(driver) => Ok(driver),
            Err(msg) => Err(CoreError::CudaUnavailable {
                library: cuda_lib_name(),
                detail: msg.clone(),
            }),
        }
    }

    fn load_and_init() -> CoreResult<Self> {
        let lib =
            unsafe { Library::new(cuda_lib_name()) }.map_err(|e| CoreError::CudaUnavailable {
                library: cuda_lib_name(),
                detail: e.to_string(),
            })?;
        let driver = unsafe {
            Self {
                cu_init: load_sym(&lib, b"cuInit\0")?,
                cu_driver_get_version: load_sym(&lib, b"cuDriverGetVersion\0")?,
                cu_get_error_name: load_sym(&lib, b"cuGetErrorName\0")?,
                cu_get_error_string: load_sym(&lib, b"cuGetErrorString\0")?,
                cu_device_get_count: load_sym(&lib, b"cuDeviceGetCount\0")?,
                cu_device_get: load_sym(&lib, b"cuDeviceGet\0")?,
                cu_device_get_name: load_sym(&lib, b"cuDeviceGetName\0")?,
                cu_device_get_attribute: load_sym(&lib, b"cuDeviceGetAttribute\0")?,
                cu_device_total_mem: load_sym(&lib, b"cuDeviceTotalMem_v2\0")?,
                cu_device_primary_ctx_retain: load_sym(&lib, b"cuDevicePrimaryCtxRetain\0")?,
                cu_device_primary_ctx_release: load_sym(&lib, b"cuDevicePrimaryCtxRelease\0")?,
                cu_ctx_set_current: load_sym(&lib, b"cuCtxSetCurrent\0")?,
                cu_ctx_synchronize: load_sym(&lib, b"cuCtxSynchronize\0")?,
                cu_mem_get_info: load_sym(&lib, b"cuMemGetInfo_v2\0")?,
                cu_mem_alloc: load_sym(&lib, b"cuMemAlloc_v2\0")?,
                cu_mem_free: load_sym(&lib, b"cuMemFree_v2\0")?,
                cu_mem_alloc_host: load_sym(&lib, b"cuMemAllocHost_v2\0")?,
                cu_mem_host_alloc: load_sym(&lib, b"cuMemHostAlloc\0")?,
                cu_mem_host_get_device_pointer: load_sym(&lib, b"cuMemHostGetDevicePointer_v2\0")?,
                cu_mem_free_host: load_sym(&lib, b"cuMemFreeHost\0")?,
                cu_memcpy_h_to_d: load_sym(&lib, b"cuMemcpyHtoD_v2\0")?,
                cu_memcpy_d_to_h: load_sym(&lib, b"cuMemcpyDtoH_v2\0")?,
                cu_memcpy_d_to_d: load_sym(&lib, b"cuMemcpyDtoD_v2\0")?,
                cu_memcpy_h_to_d_async: load_sym(&lib, b"cuMemcpyHtoDAsync_v2\0")?,
                cu_memcpy_d_to_h_async: load_sym(&lib, b"cuMemcpyDtoHAsync_v2\0")?,
                cu_memcpy_d_to_d_async: load_sym(&lib, b"cuMemcpyDtoDAsync_v2\0")?,
                cu_memset_d8: load_sym(&lib, b"cuMemsetD8_v2\0")?,
                cu_memset_d8_async: load_sym(&lib, b"cuMemsetD8Async\0")?,
                cu_stream_create: load_sym(&lib, b"cuStreamCreate\0")?,
                cu_stream_destroy: load_sym(&lib, b"cuStreamDestroy_v2\0")?,
                cu_stream_synchronize: load_sym(&lib, b"cuStreamSynchronize\0")?,
                cu_stream_wait_event: load_sym(&lib, b"cuStreamWaitEvent\0")?,
                cu_event_create: load_sym(&lib, b"cuEventCreate\0")?,
                cu_event_destroy: load_sym(&lib, b"cuEventDestroy_v2\0")?,
                cu_event_record: load_sym(&lib, b"cuEventRecord\0")?,
                cu_event_synchronize: load_sym(&lib, b"cuEventSynchronize\0")?,
                cu_event_elapsed_time: load_sym(&lib, b"cuEventElapsedTime\0")?,
                cu_module_load_data_ex: load_sym(&lib, b"cuModuleLoadDataEx\0")?,
                cu_module_unload: load_sym(&lib, b"cuModuleUnload\0")?,
                cu_module_get_function: load_sym(&lib, b"cuModuleGetFunction\0")?,
                cu_launch_kernel: load_sym(&lib, b"cuLaunchKernel\0")?,
                cu_stream_begin_capture: load_sym(&lib, b"cuStreamBeginCapture_v2\0")?,
                cu_stream_end_capture: load_sym(&lib, b"cuStreamEndCapture\0")?,
                cu_graph_instantiate: load_sym(&lib, b"cuGraphInstantiateWithFlags\0")?,
                cu_graph_launch: load_sym(&lib, b"cuGraphLaunch\0")?,
                cu_graph_destroy: load_sym(&lib, b"cuGraphDestroy\0")?,
                cu_graph_exec_destroy: load_sym(&lib, b"cuGraphExecDestroy\0")?,
                cu_mem_address_reserve: load_sym(&lib, b"cuMemAddressReserve\0")?,
                cu_mem_address_free: load_sym(&lib, b"cuMemAddressFree\0")?,
                cu_mem_create: load_sym(&lib, b"cuMemCreate\0")?,
                cu_mem_release: load_sym(&lib, b"cuMemRelease\0")?,
                cu_mem_map: load_sym(&lib, b"cuMemMap\0")?,
                cu_mem_unmap: load_sym(&lib, b"cuMemUnmap\0")?,
                cu_mem_set_access: load_sym(&lib, b"cuMemSetAccess\0")?,
                cu_mem_get_allocation_granularity: load_sym(
                    &lib,
                    b"cuMemGetAllocationGranularity\0",
                )?,
                _lib: lib,
            }
        };
        let rc = unsafe { (driver.cu_init)(0) };
        driver.check(rc, "cuInit")?;
        Ok(driver)
    }

    /// Maps a raw `CUresult` into `CoreResult`, preserving `DeviceMemoryExhausted`.
    pub fn check(&self, code: CUresult, op: &'static str) -> CoreResult<()> {
        if code == CUDA_SUCCESS {
            return Ok(());
        }
        let detail = self.describe_error(code);
        if code == CUDA_ERROR_OUT_OF_MEMORY {
            return Err(CoreError::DeviceMemoryExhausted { op, detail });
        }
        Err(CoreError::CudaFatal { op, code, detail })
    }

    /// Formats the CUDA driver error name and description.
    pub fn describe_error(&self, code: CUresult) -> String {
        let mut name_ptr = ptr::null();
        let mut msg_ptr = ptr::null();
        unsafe {
            (self.cu_get_error_name)(code, &mut name_ptr);
            (self.cu_get_error_string)(code, &mut msg_ptr);
        }
        let name = if name_ptr.is_null() {
            "UNKNOWN"
        } else {
            unsafe { CStr::from_ptr(name_ptr) }
                .to_str()
                .unwrap_or("UNKNOWN")
        };
        let msg = if msg_ptr.is_null() {
            ""
        } else {
            unsafe { CStr::from_ptr(msg_ptr) }.to_str().unwrap_or("")
        };
        if msg.is_empty() {
            name.to_string()
        } else {
            format!("{name}: {msg}")
        }
    }
}
