//! Core error taxonomy, distinguishing recoverable OOM from fatal CUDA faults.

use thiserror::Error;

/// Result alias for `infernix-core` operations.
pub type CoreResult<T> = Result<T, CoreError>;

/// Errors returned by `infernix-core`.
#[derive(Debug, Error)]
pub enum CoreError {
    /// Device memory allocation or lazy module paging ran out of VRAM (`CUDA_ERROR_OUT_OF_MEMORY`).
    #[error("device memory exhausted during {op}: {detail}")]
    DeviceMemoryExhausted { op: &'static str, detail: String },

    /// CUDA Graph instantiation or capture exceeded available memory.
    #[error("CUDA graph memory exhausted during {op}: {detail}")]
    GraphMemoryExhausted { op: &'static str, detail: String },

    /// Non-recoverable CUDA Driver or NVRTC error.
    #[error("CUDA fatal error in {op} (code {code}): {detail}")]
    CudaFatal {
        op: &'static str,
        code: i32,
        detail: String,
    },

    /// CUDA driver or NVRTC shared library could not be loaded.
    #[error("CUDA library unavailable ({library}): {detail}")]
    CudaUnavailable {
        library: &'static str,
        detail: String,
    },

    /// NVRTC kernel compilation failed with compiler log.
    #[error("NVRTC compilation failed: {0}")]
    NvrtcCompile(String),

    /// Invalid shape, alignment, format, layout, or parameter.
    #[error("invalid argument: {0}")]
    InvalidArgument(String),

    /// Integer arithmetic overflow in geometry or offset calculation.
    #[error("arithmetic overflow: {0}")]
    Overflow(&'static str),

    /// Insufficient capacity in a fixed arena or KV page pool.
    #[error("capacity exhausted: {0}")]
    CapacityExhausted(String),

    /// Operating system I/O failure.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}
