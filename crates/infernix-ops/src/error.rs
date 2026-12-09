//! Error types for `infernix-ops` CUDA kernel compilation and dispatch.

use infernix_core::CoreError;
use thiserror::Error;

/// Result alias for `infernix-ops` operations.
pub type OpsResult<T> = Result<T, OpsError>;

/// Errors produced by GPU operator validation, NVRTC compilation, or kernel execution.
#[derive(Debug, Error)]
pub enum OpsError {
    /// Propagated CUDA driver, memory, NVRTC, or core geometry error.
    #[error(transparent)]
    Core(#[from] CoreError),

    /// Invalid tensor shape, alignment, stride, or kernel parameter.
    #[error("invalid shape or argument: {0}")]
    InvalidShape(String),

    /// Weight or activation format/layout unsupported by this operator route.
    #[error("unsupported operator format: {0}")]
    UnsupportedFormat(String),
}
