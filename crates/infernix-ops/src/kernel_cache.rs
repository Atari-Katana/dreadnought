//! Thread-safe per-device NVRTC `sm_120a` kernel compilation and module cache.

use std::collections::HashMap;
use std::sync::Arc;

use infernix_core::cuda::{CudaContext, CudaModule, compile_to_ptx};
use infernix_core::tuning::{tuning_epoch, with_active_tuning};
use parking_lot::{Mutex, RwLock};

use crate::error::OpsResult;

const DEVICE_MATH_CUH: &str = include_str!("../kernels/device_math.cuh");

type KernelModuleKey = (i32, &'static str, String);
type FastModuleKey = (i32, &'static str, u64, u64);

/// Caches compiled [`CudaModule`] instances keyed by `(device_ordinal, kernel_family, compile_sig)`.
pub struct KernelCache {
    modules: Mutex<HashMap<KernelModuleKey, Arc<CudaModule>>>,
    fast: RwLock<HashMap<FastModuleKey, Arc<CudaModule>>>,
}

impl Default for KernelCache {
    fn default() -> Self {
        Self::new()
    }
}

impl KernelCache {
    /// Creates an empty NVRTC module cache.
    pub fn new() -> Self {
        Self {
            modules: Mutex::new(HashMap::new()),
            fast: RwLock::new(HashMap::new()),
        }
    }

    /// Drops all cached CUDA modules (useful when autotuning NVRTC flags).
    pub fn clear(&self) {
        self.fast.write().clear();
        self.modules.lock().clear();
    }

    /// Returns a cached module using active core NVRTC/JIT flags and no custom `-D` defines.
    pub fn get_or_compile(
        &self,
        ctx: &CudaContext,
        name: &'static str,
        source: &str,
    ) -> OpsResult<Arc<CudaModule>> {
        self.get_or_compile_with(ctx, name, source, 0, false, Vec::new)
    }

    /// Zero-allocation fast-path lookup keyed by `(device, name, variant, tuning_epoch)`.
    pub fn get_or_compile_with(
        &self,
        ctx: &CudaContext,
        name: &'static str,
        source: &str,
        variant: u64,
        strict_ieee: bool,
        make_defines: impl FnOnce() -> Vec<String>,
    ) -> OpsResult<Arc<CudaModule>> {
        let epoch = tuning_epoch();
        let key = (
            ctx.ordinal(),
            name,
            (variant << 1) | u64::from(strict_ieee),
            epoch,
        );
        if let Some(m) = self.fast.read().get(&key) {
            return Ok(Arc::clone(m));
        }
        let defines = make_defines();
        let m = self.get_or_compile_configured(ctx, name, source, &defines, strict_ieee)?;
        self.fast.write().insert(key, Arc::clone(&m));
        Ok(m)
    }

    /// Returns a cached module compiled with `defines`, active core NVRTC/JIT flags, and IEEE mode.
    pub fn get_or_compile_configured(
        &self,
        ctx: &CudaContext,
        name: &'static str,
        source: &str,
        defines: &[String],
        strict_ieee: bool,
    ) -> OpsResult<Arc<CudaModule>> {
        let arch_flag = if ctx.info().cc_major >= 12 {
            "--gpu-architecture=sm_120a"
        } else {
            return Err(crate::error::OpsError::UnsupportedFormat(format!(
                "device compute capability {}.{} < sm_120a required by Infernix",
                ctx.info().cc_major,
                ctx.info().cc_minor
            )));
        };

        let core = with_active_tuning(|t| t.core.clone());
        let mut owned_opts: Vec<String> = Vec::with_capacity(defines.len() + 6);
        owned_opts.push(arch_flag.to_owned());
        if core.nvrtc_dopt {
            owned_opts.push("--dopt=on".to_owned());
        }
        if core.nvrtc_extra_vectorization {
            owned_opts.push("--extra-device-vectorization".to_owned());
        }
        if core.nvrtc_max_registers != 0 {
            owned_opts.push(format!("--maxrregcount={}", core.nvrtc_max_registers));
        }
        if !strict_ieee {
            owned_opts.push(if core.nvrtc_fmad {
                "--fmad=true".to_owned()
            } else {
                "--fmad=false".to_owned()
            });
            if core.nvrtc_ftz {
                owned_opts.push("--ftz=true".to_owned());
            }
        }
        for def in defines {
            owned_opts.push(def.clone());
        }

        let sig = format!(
            "{}|jit={}:{}",
            owned_opts.join(";"),
            core.nvrtc_opt_level,
            core.nvrtc_max_registers
        );
        let key = (ctx.ordinal(), name, sig);
        if let Some(mod_ref) = self.modules.lock().get(&key).cloned() {
            return Ok(mod_ref);
        }

        let mut combined = String::with_capacity(DEVICE_MATH_CUH.len() + source.len() + 2);
        combined.push_str(DEVICE_MATH_CUH);
        combined.push('\n');
        combined.push_str(source);

        let opt_refs: Vec<&str> = owned_opts.iter().map(String::as_str).collect();
        let ptx = compile_to_ptx(&combined, name, &opt_refs)?;
        let module = Arc::new(CudaModule::from_image_with_jit(
            ctx,
            &ptx,
            core.nvrtc_opt_level,
            core.nvrtc_max_registers,
        )?);

        let mut guard = self.modules.lock();
        let entry = guard.entry(key).or_insert_with(|| Arc::clone(&module));
        Ok(Arc::clone(entry))
    }
}

pub(crate) fn grid_1d(n: usize, block: u32) -> u32 {
    let b = u64::from(block);
    let g = (n as u64).div_ceil(b).max(1);
    g.min(u64::from(u32::MAX)) as u32
}
