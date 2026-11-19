use thiserror::Error;

#[derive(Debug, Error)]
pub enum KernelError {
    #[error("Core slab/tensor error: {0}")]
    Core(#[from] dreadnought_core::DreadnoughtError),

    #[error("Invalid kernel dimension: {0}")]
    InvalidDimension(&'static str),

    #[error("PTX module ID {0} not found in hot-swap registry")]
    UnknownPtxModule(u64),

    #[error("Kernel symbol '{0}' missing inside compiled PTX module {1}")]
    MissingKernelSymbol(&'static str, u64),

    #[cfg(feature = "cuda")]
    #[error("CUDA Driver error: {0}")]
    CudaDriver(#[from] cudarc::driver::DriverError),

    #[cfg(feature = "cuda")]
    #[error("NVRTC PTX compile error: {0}")]
    NvrtcCompile(#[from] cudarc::nvrtc::CompileError),
}

pub type KernelResult<T> = std::result::Result<T, KernelError>;
