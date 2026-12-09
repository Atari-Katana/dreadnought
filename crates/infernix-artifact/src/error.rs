//! Error taxonomy for `.infernix`/`.ninfer` v3 containers, Safetensors,
//! PEFT LoRA adapters, ablation sidecars, and persistent format decoding.

use infernix_core::CoreError;
use thiserror::Error;

/// Result alias for `infernix-artifact` operations.
pub type ArtifactResult<T> = Result<T, ArtifactError>;

/// Errors returned while parsing, validating, writing, or decoding artifacts.
#[derive(Debug, Error)]
pub enum ArtifactError {
    /// Core geometry, alignment, arithmetic overflow, or CUDA/device error.
    #[error(transparent)]
    Core(#[from] CoreError),

    /// Malformed container framing, corrupt JSON directory, schema violation, or unsupported format.
    #[error("{0}")]
    InvalidArtifact(String),

    /// Unsupported legacy artifact format (e.g., NInfer v2).
    #[error("unsupported artifact format: {0}")]
    UnsupportedVersion(String),

    /// Missing object, binding, component, or Safetensors tensor.
    #[error("not found: {0}")]
    NotFound(String),

    /// Duplicate JSON key or duplicate declared identifier.
    #[error("duplicate {kind}: {name}")]
    Duplicate { kind: &'static str, name: String },

    /// Underlying filesystem I/O failure.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}
