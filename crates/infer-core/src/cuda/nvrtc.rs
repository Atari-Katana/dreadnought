//! NVRTC (`libnvrtc.so`) runtime compiler, PTX module loader, and kernel launcher.

use std::collections::HashMap;
use std::ffi::{CStr, CString, c_char, c_void};
use std::ptr;
use std::sync::OnceLock;

use libloading::Library;
use parking_lot::RwLock;

use super::device::CudaContext;
use super::driver::CudaDriver;
use super::ffi::*;
use super::stream::CudaStream;
use crate::error::{CoreError, CoreResult};

struct NvrtcLib {
    _lib: Library,
    nvrtc_version: FnNvrtcVersion,
    nvrtc_create_program: FnNvrtcCreateProgram,
    nvrtc_destroy_program: FnNvrtcDestroyProgram,
    nvrtc_compile_program: FnNvrtcCompileProgram,
    nvrtc_get_program_log_size: FnNvrtcGetProgramLogSize,
    nvrtc_get_program_log: FnNvrtcGetProgramLog,
    nvrtc_get_ptx_size: FnNvrtcGetPTXSize,
    nvrtc_get_ptx: FnNvrtcGetPTX,
    nvrtc_get_error_string: FnNvrtcGetErrorString,
}

unsafe fn load_nvrtc_sym<T: Copy>(lib: &Library, name: &[u8]) -> CoreResult<T> {
    let sym = unsafe { lib.get::<T>(name) }.map_err(|e| CoreError::CudaUnavailable {
        library: "libnvrtc",
        detail: format!("symbol {:?}: {e}", String::from_utf8_lossy(name)),
    })?;
    Ok(*sym)
}

fn open_nvrtc_library() -> Result<Library, String> {
    let candidates: &[&str] = if cfg!(target_os = "windows") {
        &["nvrtc64_120_0.dll", "nvrtc64_130_0.dll"]
    } else {
        &[
            "libnvrtc.so",
            "/usr/local/cuda/lib64/libnvrtc.so",
            "libnvrtc.so.12",
            "libnvrtc.so.13",
        ]
    };
    let mut last_err = String::new();
    for path in candidates {
        match unsafe { Library::new(path) } {
            Ok(lib) => return Ok(lib),
            Err(e) => last_err = format!("{path}: {e}"),
        }
    }
    Err(last_err)
}

static NVRTC: OnceLock<Result<NvrtcLib, String>> = OnceLock::new();

impl NvrtcLib {
    fn global() -> CoreResult<&'static NvrtcLib> {
        let entry = NVRTC.get_or_init(|| {
            let lib = open_nvrtc_library()?;
            let loaded = unsafe {
                Self {
                    nvrtc_version: load_nvrtc_sym(&lib, b"nvrtcVersion\0")
                        .map_err(|e| e.to_string())?,
                    nvrtc_create_program: load_nvrtc_sym(&lib, b"nvrtcCreateProgram\0")
                        .map_err(|e| e.to_string())?,
                    nvrtc_destroy_program: load_nvrtc_sym(&lib, b"nvrtcDestroyProgram\0")
                        .map_err(|e| e.to_string())?,
                    nvrtc_compile_program: load_nvrtc_sym(&lib, b"nvrtcCompileProgram\0")
                        .map_err(|e| e.to_string())?,
                    nvrtc_get_program_log_size: load_nvrtc_sym(&lib, b"nvrtcGetProgramLogSize\0")
                        .map_err(|e| e.to_string())?,
                    nvrtc_get_program_log: load_nvrtc_sym(&lib, b"nvrtcGetProgramLog\0")
                        .map_err(|e| e.to_string())?,
                    nvrtc_get_ptx_size: load_nvrtc_sym(&lib, b"nvrtcGetPTXSize\0")
                        .map_err(|e| e.to_string())?,
                    nvrtc_get_ptx: load_nvrtc_sym(&lib, b"nvrtcGetPTX\0")
                        .map_err(|e| e.to_string())?,
                    nvrtc_get_error_string: load_nvrtc_sym(&lib, b"nvrtcGetErrorString\0")
                        .map_err(|e| e.to_string())?,
                    _lib: lib,
                }
            };
            Ok(loaded)
        });
        match entry {
            Ok(n) => Ok(n),
            Err(detail) => Err(CoreError::CudaUnavailable {
                library: "libnvrtc",
                detail: detail.clone(),
            }),
        }
    }
}

/// Returns `(major, minor)` of the loaded `libnvrtc`.
pub fn nvrtc_version() -> CoreResult<(i32, i32)> {
    let nvrtc = NvrtcLib::global()?;
    let (mut maj, mut min) = (0, 0);
    let rc = unsafe { (nvrtc.nvrtc_version)(&mut maj, &mut min) };
    if rc != NVRTC_SUCCESS {
        return Err(CoreError::NvrtcCompile(format!("nvrtcVersion rc={rc}")));
    }
    Ok((maj, min))
}

/// Compiles CUDA C++ `source` into null-terminated PTX bytes via NVRTC.
pub fn compile_to_ptx(source: &str, name: &str, options: &[&str]) -> CoreResult<Vec<u8>> {
    let nvrtc = NvrtcLib::global()?;
    let c_src = CString::new(source).map_err(|e| CoreError::InvalidArgument(e.to_string()))?;
    let c_name = CString::new(name).map_err(|e| CoreError::InvalidArgument(e.to_string()))?;

    let mut prog: NvrtcProgram = ptr::null_mut();
    let rc = unsafe {
        (nvrtc.nvrtc_create_program)(
            &mut prog,
            c_src.as_ptr(),
            c_name.as_ptr(),
            0,
            ptr::null(),
            ptr::null(),
        )
    };
    if rc != NVRTC_SUCCESS {
        let msg = unsafe { CStr::from_ptr((nvrtc.nvrtc_get_error_string)(rc)) }
            .to_string_lossy()
            .into_owned();
        return Err(CoreError::NvrtcCompile(format!(
            "nvrtcCreateProgram: {msg}"
        )));
    }

    let c_opts: Vec<CString> = options
        .iter()
        .map(|s| CString::new(*s).map_err(|e| CoreError::InvalidArgument(e.to_string())))
        .collect::<CoreResult<Vec<_>>>()?;
    let opt_ptrs: Vec<*const c_char> = c_opts.iter().map(|s| s.as_ptr()).collect();

    let comp_rc =
        unsafe { (nvrtc.nvrtc_compile_program)(prog, opt_ptrs.len() as i32, opt_ptrs.as_ptr()) };
    if comp_rc != NVRTC_SUCCESS {
        let mut log_sz = 0usize;
        unsafe { (nvrtc.nvrtc_get_program_log_size)(prog, &mut log_sz) };
        let mut log_buf = vec![0u8; log_sz.max(1)];
        unsafe {
            (nvrtc.nvrtc_get_program_log)(prog, log_buf.as_mut_ptr().cast::<c_char>());
            (nvrtc.nvrtc_destroy_program)(&mut prog);
        }
        let log_str = String::from_utf8_lossy(&log_buf)
            .trim_end_matches('\0')
            .to_string();
        return Err(CoreError::NvrtcCompile(log_str));
    }

    let mut ptx_sz = 0usize;
    let rc = unsafe { (nvrtc.nvrtc_get_ptx_size)(prog, &mut ptx_sz) };
    if rc != NVRTC_SUCCESS {
        unsafe { (nvrtc.nvrtc_destroy_program)(&mut prog) };
        return Err(CoreError::NvrtcCompile(format!("nvrtcGetPTXSize rc={rc}")));
    }
    let mut ptx = vec![0u8; ptx_sz];
    let rc = unsafe { (nvrtc.nvrtc_get_ptx)(prog, ptx.as_mut_ptr().cast::<c_char>()) };
    unsafe { (nvrtc.nvrtc_destroy_program)(&mut prog) };
    if rc != NVRTC_SUCCESS {
        return Err(CoreError::NvrtcCompile(format!("nvrtcGetPTX rc={rc}")));
    }
    Ok(ptx)
}

#[derive(Clone, Copy)]
struct CachedFunc(CUfunction);
unsafe impl Send for CachedFunc {}
unsafe impl Sync for CachedFunc {}

/// Loaded CUDA device module (`CUmodule`) with lock-protected cached kernel handles.
pub struct CudaModule {
    raw: CUmodule,
    functions: RwLock<HashMap<Box<str>, CachedFunc>>,
}

unsafe impl Send for CudaModule {}
unsafe impl Sync for CudaModule {}

impl CudaModule {
    /// Loads PTX or cubin bytes into `ctx` using active core JIT tunables.
    pub fn from_image(ctx: &CudaContext, image: &[u8]) -> CoreResult<Self> {
        let core = &crate::tuning::active_tuning().core;
        Self::from_image_with_jit(ctx, image, core.nvrtc_opt_level, core.nvrtc_max_registers)
    }

    /// Loads PTX or cubin bytes into `ctx` with explicit CUDA JIT optimization level and register cap.
    pub fn from_image_with_jit(
        ctx: &CudaContext,
        image: &[u8],
        opt_level: u32,
        max_registers: u32,
    ) -> CoreResult<Self> {
        ctx.make_current()?;
        if image.is_empty() {
            return Err(CoreError::InvalidArgument("empty CUDA module image".into()));
        }
        let drv = CudaDriver::global()?;
        let mut opts: Vec<std::ffi::c_int> = Vec::with_capacity(2);
        let mut vals: Vec<*mut c_void> = Vec::with_capacity(2);
        if opt_level != 4 {
            opts.push(CU_JIT_OPTIMIZATION_LEVEL);
            vals.push((opt_level.min(4) as usize) as *mut c_void);
        }
        if max_registers != 0 {
            opts.push(CU_JIT_MAX_REGISTERS);
            vals.push((max_registers as usize) as *mut c_void);
        }
        let mut raw: CUmodule = ptr::null_mut();
        let rc = unsafe {
            (drv.cu_module_load_data_ex)(
                &mut raw,
                image.as_ptr().cast::<c_void>(),
                opts.len() as std::ffi::c_uint,
                if opts.is_empty() {
                    ptr::null_mut()
                } else {
                    opts.as_mut_ptr()
                },
                if vals.is_empty() {
                    ptr::null_mut()
                } else {
                    vals.as_mut_ptr()
                },
            )
        };
        drv.check(rc, "cuModuleLoadDataEx")?;
        Ok(Self {
            raw,
            functions: RwLock::new(HashMap::new()),
        })
    }

    /// Resolves a `__global__` kernel symbol by name (cached after first lookup with zero allocations).
    pub fn function(&self, name: &str) -> CoreResult<CudaFunction<'_>> {
        if let Some(&cf) = self.functions.read().get(name) {
            return Ok(CudaFunction {
                _module: self,
                raw: cf.0,
            });
        }
        let c_name = CString::new(name).map_err(|e| CoreError::InvalidArgument(e.to_string()))?;
        let drv = CudaDriver::global()?;
        let mut func: CUfunction = ptr::null_mut();
        let rc = unsafe { (drv.cu_module_get_function)(&mut func, self.raw, c_name.as_ptr()) };
        drv.check(rc, "cuModuleGetFunction")?;
        self.functions.write().insert(name.into(), CachedFunc(func));
        Ok(CudaFunction {
            _module: self,
            raw: func,
        })
    }
}

impl Drop for CudaModule {
    fn drop(&mut self) {
        if !self.raw.is_null()
            && let Ok(drv) = CudaDriver::global()
        {
            unsafe {
                (drv.cu_module_unload)(self.raw);
            }
        }
    }
}

/// Launchable kernel handle tied to its owning [`CudaModule`].
pub struct CudaFunction<'m> {
    _module: &'m CudaModule,
    raw: CUfunction,
}

impl<'m> CudaFunction<'m> {
    /// Launches this kernel on `stream`.
    ///
    /// # Safety
    /// `params` must match the kernel's exact ABI signature and device pointers must remain valid
    /// until `stream` finishes executing the launch.
    pub unsafe fn launch(
        &self,
        grid: [u32; 3],
        block: [u32; 3],
        shared_mem_bytes: u32,
        stream: &CudaStream,
        params: &mut [*mut c_void],
    ) -> CoreResult<()> {
        let drv = CudaDriver::global()?;
        let rc = unsafe {
            (drv.cu_launch_kernel)(
                self.raw,
                grid[0],
                grid[1],
                grid[2],
                block[0],
                block[1],
                block[2],
                shared_mem_bytes,
                stream.raw(),
                params.as_mut_ptr(),
                ptr::null_mut(),
            )
        };
        drv.check(rc, "cuLaunchKernel")
    }
}
