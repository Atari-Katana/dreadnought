//! Raw C ABI definitions for CUDA Driver API (`libcuda.so.1`) and NVRTC (`libnvrtc.so`).

#![allow(non_camel_case_types, dead_code)]

use std::ffi::{c_char, c_int, c_uint, c_ulonglong, c_void};

pub type CUresult = c_int;
pub type CUdevice = c_int;
pub type CUdeviceptr = u64;
pub type CUcontext = *mut c_void;
pub type CUstream = *mut c_void;
pub type CUevent = *mut c_void;
pub type CUmodule = *mut c_void;
pub type CUfunction = *mut c_void;
pub type CUgraph = *mut c_void;
pub type CUgraphExec = *mut c_void;
pub type CUmemGenericAllocationHandle = c_ulonglong;
pub type NvrtcProgram = *mut c_void;
pub type NvrtcResult = c_int;

pub const CUDA_SUCCESS: CUresult = 0;
pub const CUDA_ERROR_OUT_OF_MEMORY: CUresult = 2;
pub const NVRTC_SUCCESS: NvrtcResult = 0;

pub const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: c_int = 16;
pub const CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN: c_int = 97;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;
pub const CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED: c_int = 102;

pub const CU_STREAM_NON_BLOCKING: c_uint = 1;
pub const CU_EVENT_DISABLE_TIMING: c_uint = 2;
pub const CU_STREAM_CAPTURE_MODE_THREAD_LOCAL: c_int = 1;
pub const CU_MEMHOSTALLOC_DEVICEMAP: c_uint = 0x02;

pub const CU_MEM_ALLOCATION_TYPE_PINNED: c_int = 1;
pub const CU_MEM_LOCATION_TYPE_DEVICE: c_int = 1;
pub const CU_MEM_ACCESS_FLAGS_PROT_READWRITE: c_int = 3;
pub const CU_MEM_ALLOC_GRANULARITY_MINIMUM: c_int = 0;
pub const CU_MEM_ALLOC_GRANULARITY_RECOMMENDED: c_int = 1;

pub const CU_JIT_MAX_REGISTERS: c_int = 0;
pub const CU_JIT_OPTIMIZATION_LEVEL: c_int = 7;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct CUmemLocation {
    pub type_: c_int,
    pub id: c_int,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct CUmemAllocationProp {
    pub type_: c_int,
    pub requested_handle_types: c_int,
    pub location: CUmemLocation,
    pub win32_handle_meta_data: *mut c_void,
    pub alloc_flags: CUmemAllocationPropAllocFlags,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct CUmemAllocationPropAllocFlags {
    pub compression_type: u8,
    pub gpu_direct_rdma_capable: u8,
    pub usage: u16,
    pub reserved: [u8; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct CUmemAccessDesc {
    pub location: CUmemLocation,
    pub flags: c_int,
}

// Driver API function pointer types.
pub type FnCuInit = unsafe extern "C" fn(c_uint) -> CUresult;
pub type FnCuDriverGetVersion = unsafe extern "C" fn(*mut c_int) -> CUresult;
pub type FnCuGetErrorName = unsafe extern "C" fn(CUresult, *mut *const c_char) -> CUresult;
pub type FnCuGetErrorString = unsafe extern "C" fn(CUresult, *mut *const c_char) -> CUresult;
pub type FnCuDeviceGetCount = unsafe extern "C" fn(*mut c_int) -> CUresult;
pub type FnCuDeviceGet = unsafe extern "C" fn(*mut CUdevice, c_int) -> CUresult;
pub type FnCuDeviceGetName = unsafe extern "C" fn(*mut c_char, c_int, CUdevice) -> CUresult;
pub type FnCuDeviceGetAttribute = unsafe extern "C" fn(*mut c_int, c_int, CUdevice) -> CUresult;
pub type FnCuDeviceTotalMemV2 = unsafe extern "C" fn(*mut usize, CUdevice) -> CUresult;
pub type FnCuDevicePrimaryCtxRetain = unsafe extern "C" fn(*mut CUcontext, CUdevice) -> CUresult;
pub type FnCuDevicePrimaryCtxRelease = unsafe extern "C" fn(CUdevice) -> CUresult;
pub type FnCuCtxSetCurrent = unsafe extern "C" fn(CUcontext) -> CUresult;
pub type FnCuCtxSynchronize = unsafe extern "C" fn() -> CUresult;
pub type FnCuMemGetInfoV2 = unsafe extern "C" fn(*mut usize, *mut usize) -> CUresult;
pub type FnCuMemAllocV2 = unsafe extern "C" fn(*mut CUdeviceptr, usize) -> CUresult;
pub type FnCuMemFreeV2 = unsafe extern "C" fn(CUdeviceptr) -> CUresult;
pub type FnCuMemAllocHostV2 = unsafe extern "C" fn(*mut *mut c_void, usize) -> CUresult;
pub type FnCuMemHostAlloc = unsafe extern "C" fn(*mut *mut c_void, usize, c_uint) -> CUresult;
pub type FnCuMemHostGetDevicePointerV2 =
    unsafe extern "C" fn(*mut CUdeviceptr, *mut c_void, c_uint) -> CUresult;
pub type FnCuMemFreeHost = unsafe extern "C" fn(*mut c_void) -> CUresult;
pub type FnCuMemcpyHtoDV2 = unsafe extern "C" fn(CUdeviceptr, *const c_void, usize) -> CUresult;
pub type FnCuMemcpyDtoHV2 = unsafe extern "C" fn(*mut c_void, CUdeviceptr, usize) -> CUresult;
pub type FnCuMemcpyDtoDV2 = unsafe extern "C" fn(CUdeviceptr, CUdeviceptr, usize) -> CUresult;
pub type FnCuMemcpyHtoDAsyncV2 =
    unsafe extern "C" fn(CUdeviceptr, *const c_void, usize, CUstream) -> CUresult;
pub type FnCuMemcpyDtoHAsyncV2 =
    unsafe extern "C" fn(*mut c_void, CUdeviceptr, usize, CUstream) -> CUresult;
pub type FnCuMemcpyDtoDAsyncV2 =
    unsafe extern "C" fn(CUdeviceptr, CUdeviceptr, usize, CUstream) -> CUresult;
pub type FnCuMemsetD8V2 = unsafe extern "C" fn(CUdeviceptr, u8, usize) -> CUresult;
pub type FnCuMemsetD8Async = unsafe extern "C" fn(CUdeviceptr, u8, usize, CUstream) -> CUresult;
pub type FnCuStreamCreate = unsafe extern "C" fn(*mut CUstream, c_uint) -> CUresult;
pub type FnCuStreamDestroyV2 = unsafe extern "C" fn(CUstream) -> CUresult;
pub type FnCuStreamSynchronize = unsafe extern "C" fn(CUstream) -> CUresult;
pub type FnCuStreamWaitEvent = unsafe extern "C" fn(CUstream, CUevent, c_uint) -> CUresult;
pub type FnCuEventCreate = unsafe extern "C" fn(*mut CUevent, c_uint) -> CUresult;
pub type FnCuEventDestroyV2 = unsafe extern "C" fn(CUevent) -> CUresult;
pub type FnCuEventRecord = unsafe extern "C" fn(CUevent, CUstream) -> CUresult;
pub type FnCuEventSynchronize = unsafe extern "C" fn(CUevent) -> CUresult;
pub type FnCuEventElapsedTime = unsafe extern "C" fn(*mut f32, CUevent, CUevent) -> CUresult;
pub type FnCuModuleLoadDataEx = unsafe extern "C" fn(
    *mut CUmodule,
    *const c_void,
    c_uint,
    *mut c_int,
    *mut *mut c_void,
) -> CUresult;
pub type FnCuModuleUnload = unsafe extern "C" fn(CUmodule) -> CUresult;
pub type FnCuModuleGetFunction =
    unsafe extern "C" fn(*mut CUfunction, CUmodule, *const c_char) -> CUresult;
pub type FnCuLaunchKernel = unsafe extern "C" fn(
    CUfunction,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    CUstream,
    *mut *mut c_void,
    *mut *mut c_void,
) -> CUresult;
pub type FnCuStreamBeginCaptureV2 = unsafe extern "C" fn(CUstream, c_int) -> CUresult;
pub type FnCuStreamEndCapture = unsafe extern "C" fn(CUstream, *mut CUgraph) -> CUresult;
pub type FnCuGraphInstantiateWithFlags =
    unsafe extern "C" fn(*mut CUgraphExec, CUgraph, u64) -> CUresult;
pub type FnCuGraphLaunch = unsafe extern "C" fn(CUgraphExec, CUstream) -> CUresult;
pub type FnCuGraphDestroy = unsafe extern "C" fn(CUgraph) -> CUresult;
pub type FnCuGraphExecDestroy = unsafe extern "C" fn(CUgraphExec) -> CUresult;

// CUDA VMM function pointer types.
pub type FnCuMemAddressReserve =
    unsafe extern "C" fn(*mut CUdeviceptr, usize, usize, CUdeviceptr, c_ulonglong) -> CUresult;
pub type FnCuMemAddressFree = unsafe extern "C" fn(CUdeviceptr, usize) -> CUresult;
pub type FnCuMemCreate = unsafe extern "C" fn(
    *mut CUmemGenericAllocationHandle,
    usize,
    *const CUmemAllocationProp,
    c_ulonglong,
) -> CUresult;
pub type FnCuMemRelease = unsafe extern "C" fn(CUmemGenericAllocationHandle) -> CUresult;
pub type FnCuMemMap = unsafe extern "C" fn(
    CUdeviceptr,
    usize,
    usize,
    CUmemGenericAllocationHandle,
    c_ulonglong,
) -> CUresult;
pub type FnCuMemUnmap = unsafe extern "C" fn(CUdeviceptr, usize) -> CUresult;
pub type FnCuMemSetAccess =
    unsafe extern "C" fn(CUdeviceptr, usize, *const CUmemAccessDesc, usize) -> CUresult;
pub type FnCuMemGetAllocationGranularity =
    unsafe extern "C" fn(*mut usize, *const CUmemAllocationProp, c_int) -> CUresult;

// NVRTC function pointer types.
pub type FnNvrtcVersion = unsafe extern "C" fn(*mut c_int, *mut c_int) -> NvrtcResult;
pub type FnNvrtcCreateProgram = unsafe extern "C" fn(
    *mut NvrtcProgram,
    *const c_char,
    *const c_char,
    c_int,
    *const *const c_char,
    *const *const c_char,
) -> NvrtcResult;
pub type FnNvrtcDestroyProgram = unsafe extern "C" fn(*mut NvrtcProgram) -> NvrtcResult;
pub type FnNvrtcCompileProgram =
    unsafe extern "C" fn(NvrtcProgram, c_int, *const *const c_char) -> NvrtcResult;
pub type FnNvrtcGetProgramLogSize = unsafe extern "C" fn(NvrtcProgram, *mut usize) -> NvrtcResult;
pub type FnNvrtcGetProgramLog = unsafe extern "C" fn(NvrtcProgram, *mut c_char) -> NvrtcResult;
pub type FnNvrtcGetPTXSize = unsafe extern "C" fn(NvrtcProgram, *mut usize) -> NvrtcResult;
pub type FnNvrtcGetPTX = unsafe extern "C" fn(NvrtcProgram, *mut c_char) -> NvrtcResult;
pub type FnNvrtcGetErrorString = unsafe extern "C" fn(NvrtcResult) -> *const c_char;
