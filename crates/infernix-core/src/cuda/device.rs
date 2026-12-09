//! CUDA device discovery, capability inspection, and RAII primary context management.

use std::ffi::CStr;

use super::driver::CudaDriver;
use super::ffi::*;
use crate::error::{CoreError, CoreResult};

/// Static properties discovered for one CUDA GPU.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CudaDeviceInfo {
    pub ordinal: i32,
    pub name: String,
    pub cc_major: i32,
    pub cc_minor: i32,
    pub sm_count: i32,
    pub max_shared_mem_per_block_optin: i32,
    pub vmm_supported: bool,
    pub total_vram_bytes: usize,
    pub driver_version: i32,
}

/// Live device memory reading (`cuMemGetInfo_v2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeviceMemInfo {
    pub free_bytes: usize,
    pub total_bytes: usize,
}

/// Returns the number of CUDA-capable GPUs.
pub fn device_count() -> CoreResult<i32> {
    let drv = CudaDriver::global()?;
    let mut count = 0;
    let rc = unsafe { (drv.cu_device_get_count)(&mut count) };
    drv.check(rc, "cuDeviceGetCount")?;
    Ok(count)
}

/// Queries device capabilities for GPU `ordinal`.
pub fn inspect_device(ordinal: i32) -> CoreResult<CudaDeviceInfo> {
    let drv = CudaDriver::global()?;
    let mut driver_version = 0;
    let rc = unsafe { (drv.cu_driver_get_version)(&mut driver_version) };
    drv.check(rc, "cuDriverGetVersion")?;

    let mut dev: CUdevice = 0;
    let rc = unsafe { (drv.cu_device_get)(&mut dev, ordinal) };
    drv.check(rc, "cuDeviceGet")?;

    let mut buf = [0i8; 256];
    let rc = unsafe { (drv.cu_device_get_name)(buf.as_mut_ptr(), buf.len() as i32, dev) };
    drv.check(rc, "cuDeviceGetName")?;
    let name = unsafe { CStr::from_ptr(buf.as_ptr()) }
        .to_string_lossy()
        .into_owned();

    let attr = |id: i32| -> CoreResult<i32> {
        let mut val = 0;
        let rc = unsafe { (drv.cu_device_get_attribute)(&mut val, id, dev) };
        drv.check(rc, "cuDeviceGetAttribute")?;
        Ok(val)
    };

    let mut total_vram_bytes = 0usize;
    let rc = unsafe { (drv.cu_device_total_mem)(&mut total_vram_bytes, dev) };
    drv.check(rc, "cuDeviceTotalMem_v2")?;

    Ok(CudaDeviceInfo {
        ordinal,
        name,
        cc_major: attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)?,
        cc_minor: attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)?,
        sm_count: attr(CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)?,
        max_shared_mem_per_block_optin: attr(
            CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN,
        )?,
        vmm_supported: attr(CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED)? != 0,
        total_vram_bytes,
        driver_version,
    })
}

/// Owns a retained CUDA primary context for one device ordinal.
pub struct CudaContext {
    ordinal: i32,
    device: CUdevice,
    raw: CUcontext,
    info: CudaDeviceInfo,
}

unsafe impl Send for CudaContext {}
unsafe impl Sync for CudaContext {}

impl CudaContext {
    /// Retains and activates the primary CUDA context for `ordinal`.
    pub fn new(ordinal: i32) -> CoreResult<Self> {
        let count = device_count()?;
        if ordinal < 0 || ordinal >= count {
            return Err(CoreError::InvalidArgument(format!(
                "CUDA device ordinal {ordinal} out of range (count={count})"
            )));
        }
        let drv = CudaDriver::global()?;
        let mut device: CUdevice = 0;
        let rc = unsafe { (drv.cu_device_get)(&mut device, ordinal) };
        drv.check(rc, "cuDeviceGet")?;

        let mut raw: CUcontext = std::ptr::null_mut();
        let rc = unsafe { (drv.cu_device_primary_ctx_retain)(&mut raw, device) };
        drv.check(rc, "cuDevicePrimaryCtxRetain")?;

        let rc = unsafe { (drv.cu_ctx_set_current)(raw) };
        if let Err(err) = drv.check(rc, "cuCtxSetCurrent") {
            unsafe { (drv.cu_device_primary_ctx_release)(device) };
            return Err(err);
        }

        let info = inspect_device(ordinal)?;
        Ok(Self {
            ordinal,
            device,
            raw,
            info,
        })
    }

    pub fn ordinal(&self) -> i32 {
        self.ordinal
    }

    pub fn device_handle(&self) -> CUdevice {
        self.device
    }

    pub fn info(&self) -> &CudaDeviceInfo {
        &self.info
    }

    /// Binds this context to the calling host thread.
    pub fn make_current(&self) -> CoreResult<()> {
        let drv = CudaDriver::global()?;
        let rc = unsafe { (drv.cu_ctx_set_current)(self.raw) };
        drv.check(rc, "cuCtxSetCurrent")
    }

    /// Synchronizes all work on the current CUDA context.
    pub fn synchronize(&self) -> CoreResult<()> {
        self.make_current()?;
        let drv = CudaDriver::global()?;
        let rc = unsafe { (drv.cu_ctx_synchronize)() };
        drv.check(rc, "cuCtxSynchronize")
    }

    /// Queries live free and total device memory (`cuMemGetInfo_v2`).
    pub fn mem_info(&self) -> CoreResult<DeviceMemInfo> {
        self.make_current()?;
        let drv = CudaDriver::global()?;
        let mut free_bytes = 0usize;
        let mut total_bytes = 0usize;
        let rc = unsafe { (drv.cu_mem_get_info)(&mut free_bytes, &mut total_bytes) };
        drv.check(rc, "cuMemGetInfo_v2")?;
        Ok(DeviceMemInfo {
            free_bytes,
            total_bytes,
        })
    }
}

impl Drop for CudaContext {
    fn drop(&mut self) {
        if let Ok(drv) = CudaDriver::global() {
            unsafe {
                (drv.cu_device_primary_ctx_release)(self.device);
            }
        }
    }
}
