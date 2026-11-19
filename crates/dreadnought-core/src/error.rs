use thiserror::Error;

#[derive(Debug, Error)]
pub enum DreadnoughtError {
    #[error("VRAM Slab Out of Memory: requested {requested} pages, only {available} free")]
    SlabOutOfMemory { requested: usize, available: usize },

    #[error("Invalid PageId {0}: out of physical slab bounds ({1} total pages)")]
    InvalidPageId(u32, usize),

    #[error("Double-free or invalid reference count decrement on PageId {0}")]
    PageRefUnderflow(u32),

    #[error("Pinned prefix page {0} cannot be evicted during live serving")]
    CannotEvictPinnedPage(u32),

    #[error("Shape mismatch: expected {expected:?}, got {actual:?}")]
    ShapeMismatch {
        expected: Vec<usize>,
        actual: Vec<usize>,
    },

    #[error("I/O error mapping model weights: {0}")]
    Io(#[from] std::io::Error),

    #[error("Corrupt or unsupported weight container ({format}): {reason}")]
    WeightFormat {
        format: &'static str,
        reason: String,
    },

    #[error("Missing required model tensor '{0}'")]
    MissingTensor(String),

    #[cfg(feature = "cuda")]
    #[error("CUDA Driver Error: {0}")]
    CudaDriver(#[from] cudarc::driver::DriverError),
}

pub type Result<T> = std::result::Result<T, DreadnoughtError>;
