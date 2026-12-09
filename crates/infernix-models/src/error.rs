//! Error types for model configuration, weight binding, and GPU forward execution.

use infernix_artifact::ArtifactError;
use infernix_core::CoreError;
use infernix_media::MediaError;
use infernix_ops::OpsError;
use infernix_text::TextError;
use thiserror::Error;

/// Unified error returned by `infernix-models`.
#[derive(Debug, Error)]
pub enum ModelError {
    #[error("core error: {0}")]
    Core(#[from] CoreError),

    #[error("artifact error: {0}")]
    Artifact(#[from] ArtifactError),

    #[error("ops error: {0}")]
    Ops(#[from] OpsError),

    #[error("text error: {0}")]
    Text(#[from] TextError),

    #[error("media error: {0}")]
    Media(#[from] MediaError),

    #[error("unsupported architecture: {0}")]
    UnsupportedArchitecture(String),

    #[error("invalid model config: {0}")]
    InvalidConfig(String),

    #[error("missing required weight binding '{0}'")]
    MissingWeight(String),

    #[error("weight shape/format mismatch for '{name}': {detail}")]
    ShapeMismatch { name: String, detail: String },

    #[error("invalid forward input: {0}")]
    InvalidInput(String),
}

/// Convenience alias for results returned by `infernix-models`.
pub type ModelResult<T> = Result<T, ModelError>;
