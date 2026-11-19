use ahash::AHasher;
use serde::{Deserialize, Serialize};
use std::hash::{Hash, Hasher};

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct HardwareFingerprint {
    pub device_name: String,
    pub compute_major: u32,
    pub compute_minor: u32,
    pub sm_count: u32,
    pub max_shared_mem_per_block: usize,
    pub l2_cache_bytes: usize,
    pub total_vram_bytes: u64,
}

impl HardwareFingerprint {
    /// Deterministic 64-bit hardware signature used to partition `redb` profile keys.
    pub fn signature_hash(&self) -> u64 {
        let mut hasher = AHasher::default();
        self.device_name.hash(&mut hasher);
        self.compute_major.hash(&mut hasher);
        self.compute_minor.hash(&mut hasher);
        self.sm_count.hash(&mut hasher);
        self.max_shared_mem_per_block.hash(&mut hasher);
        self.l2_cache_bytes.hash(&mut hasher);
        hasher.finish()
    }

    /// Formats the virtual PTX target string (e.g., `"compute_89"`, `"compute_120"`) for NVRTC.
    pub fn nvrtc_arch_flag(&self) -> String {
        format!("compute_{}{}", self.compute_major, self.compute_minor)
    }

    /// Queries live CUDA device attributes on `ordinal` via `cudarc` driver bindings.
    #[cfg(feature = "cuda")]
    pub fn probe_cuda_device(ordinal: usize) -> Result<Self, cudarc::driver::DriverError> {
        use cudarc::driver::sys::CUdevice_attribute_enum as Attr;
        let dev = cudarc::driver::CudaDevice::new(ordinal)?;
        let name = dev.name()?;
        let major = dev.attribute(Attr::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)? as u32;
        let minor = dev.attribute(Attr::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)? as u32;
        let sm_count = dev.attribute(Attr::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)? as u32;
        let max_smem =
            dev.attribute(Attr::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN)? as usize;
        let l2_bytes = dev.attribute(Attr::CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE)? as usize;
        let (_free, total) = cudarc::driver::result::mem_get_info()?;
        Ok(Self {
            device_name: name,
            compute_major: major,
            compute_minor: minor,
            sm_count,
            max_shared_mem_per_block: max_smem.max(49_152),
            l2_cache_bytes: l2_bytes,
            total_vram_bytes: total as u64,
        })
    }

    /// Reference Blackwell GeForce RTX 5060 Ti 16GB profile for offline/host-mock testing.
    pub fn mock_rtx_5060_ti_16gb() -> Self {
        Self {
            device_name: "NVIDIA GeForce RTX 5060 Ti".to_string(),
            compute_major: 12,
            compute_minor: 0,
            sm_count: 36,
            max_shared_mem_per_block: 101_376, // ~99 KiB opt-in shared memory per block
            l2_cache_bytes: 33_554_432,        // 32 MiB L2
            total_vram_bytes: 16 * 1024 * 1024 * 1024,
        }
    }
}
