use crate::cuda_src::DREADNOUGHT_NVRTC_SOURCE;
use crate::error::{KernelError, KernelResult};
use ahash::AHashMap;
use arc_swap::ArcSwap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

/// Metadata & compiled PTX artifact stored inside the wait-free registry.
#[derive(Clone, Debug)]
pub struct CompiledPtxArtifact {
    pub module_id: u64,
    pub head_dim: usize,
    pub tokens_per_page: usize,
    pub arch_flag: String,
    pub ptx_text: String,
}

/// Lock-free copy-on-write PTX registry read on every forward pass via `ArcSwap`.
pub struct PtxHotRegistry {
    modules: ArcSwap<AHashMap<u64, Arc<CompiledPtxArtifact>>>,
    next_id: AtomicU64,
    #[cfg(feature = "cuda")]
    device: Option<Arc<cudarc::driver::CudaDevice>>,
}

impl PtxHotRegistry {
    pub fn new_host() -> Self {
        Self {
            modules: ArcSwap::from_pointee(AHashMap::new()),
            next_id: AtomicU64::new(1),
            #[cfg(feature = "cuda")]
            device: None,
        }
    }

    #[cfg(feature = "cuda")]
    pub fn new_cuda(device: Arc<cudarc::driver::CudaDevice>) -> Self {
        Self {
            modules: ArcSwap::from_pointee(AHashMap::new()),
            next_id: AtomicU64::new(1),
            device: Some(device),
        }
    }

    pub fn compile_and_register(
        &self,
        custom_source: Option<&str>,
        head_dim: usize,
        tokens_per_page: usize,
        sm_arch: &str,
    ) -> KernelResult<u64> {
        let src = custom_source.unwrap_or(DREADNOUGHT_NVRTC_SOURCE);
        let module_id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let ptx_text =
            self.nvrtc_compile_internal(src, head_dim, tokens_per_page, sm_arch, module_id)?;
        let artifact = Arc::new(CompiledPtxArtifact {
            module_id,
            head_dim,
            tokens_per_page,
            arch_flag: sm_arch.to_string(),
            ptx_text,
        });
        self.modules.rcu(|current| {
            let mut next = (**current).clone();
            next.insert(module_id, artifact.clone());
            next
        });
        Ok(module_id)
    }

    /// Wait-free lookup on the inference hot path (~2 ns).
    #[inline]
    pub fn get(&self, module_id: u64) -> KernelResult<Arc<CompiledPtxArtifact>> {
        let guard = self.modules.load();
        guard
            .get(&module_id)
            .cloned()
            .ok_or(KernelError::UnknownPtxModule(module_id))
    }

    /// Garbage-collects unreferenced historical PTX mutations during Warden maintenance.
    pub fn retain_only(&self, keep_ids: &[u64]) {
        self.modules.rcu(|current| {
            let mut next = (**current).clone();
            next.retain(|id, _| keep_ids.contains(id));
            next
        });
    }

    pub fn len(&self) -> usize {
        self.modules.load().len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[cfg(feature = "cuda")]
    fn nvrtc_compile_internal(
        &self,
        src: &str,
        head_dim: usize,
        tokens_per_page: usize,
        sm_arch: &str,
        module_id: u64,
    ) -> KernelResult<String> {
        let Some(ref device) = self.device else {
            return Ok(format!(
                "// Host-emulated PTX artifact #{module_id} (arch={sm_arch}, D={head_dim}, TPP={tokens_per_page})\n{src}"
            ));
        };
        use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions};
        let opts = CompileOptions {
            arch: Some(Box::leak(sm_arch.to_string().into_boxed_str())),
            options: vec![
                format!("-DHEAD_DIM={head_dim}"),
                format!("-DTOKENS_PER_PAGE={tokens_per_page}"),
                "--use_fast_math".to_string(),
            ],
            ..Default::default()
        };
        let ptx = compile_ptx_with_opts(src, opts)?;
        let raw_ptx = ptx.to_src();
        let mod_name: &'static str =
            Box::leak(format!("dreadnought_ptx_{module_id}").into_boxed_str());
        device.load_ptx(
            ptx,
            mod_name,
            &[
                "fused_rmsnorm_rope_f32",
                "apply_vocab_bitmask_f32",
                "paged_tree_attention_f32",
            ],
        )?;
        Ok(raw_ptx)
    }

    #[cfg(not(feature = "cuda"))]
    fn nvrtc_compile_internal(
        &self,
        src: &str,
        head_dim: usize,
        tokens_per_page: usize,
        sm_arch: &str,
        _module_id: u64,
    ) -> KernelResult<String> {
        Ok(format!(
            "// .version 8.5\n// .target {sm_arch}\n// -DHEAD_DIM={head_dim} -DTOKENS_PER_PAGE={tokens_per_page}\n// src_bytes={}\n",
            src.len()
        ))
    }
}
