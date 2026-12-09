//! Thread-safe per-device NVRTC `sm_120a` kernel compilation and module cache.

use std::collections::HashMap;
use std::sync::Arc;

use infernix_core::cuda::{CudaContext, CudaModule, compile_to_ptx};
use parking_lot::Mutex;

use crate::error::OpsResult;

const DEVICE_MATH_CUH: &str = include_str!("../kernels/device_math.cuh");

/// Caches compiled [`CudaModule`] instances keyed by `(device_ordinal, kernel_family)`.
pub struct KernelCache {
    modules: Mutex<HashMap<(i32, &'static str), Arc<CudaModule>>>,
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
        }
    }

    /// Returns a cached module for `(ctx.ordinal(), name)` or compiles `source` with
    /// `device_math.cuh` prepended for `sm_120a` and loads it into `ctx`.
    pub fn get_or_compile(
        &self,
        ctx: &CudaContext,
        name: &'static str,
        source: &str,
    ) -> OpsResult<Arc<CudaModule>> {
        let key = (ctx.ordinal(), name);
        if let Some(mod_ref) = self.modules.lock().get(&key).cloned() {
            return Ok(mod_ref);
        }

        let mut combined = String::with_capacity(DEVICE_MATH_CUH.len() + source.len() + 2);
        combined.push_str(DEVICE_MATH_CUH);
        combined.push('\n');
        combined.push_str(source);

        let arch_flag = if ctx.info().cc_major >= 12 {
            "--gpu-architecture=sm_120a"
        } else {
            return Err(crate::error::OpsError::UnsupportedFormat(format!(
                "device compute capability {}.{} < sm_120a required by Infernix",
                ctx.info().cc_major,
                ctx.info().cc_minor
            )));
        };

        let ptx = compile_to_ptx(&combined, name, &[arch_flag])?;
        let module = Arc::new(CudaModule::from_image(ctx, &ptx)?);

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
