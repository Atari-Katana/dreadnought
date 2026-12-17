//! Error types returned across `infer-runtime`.

use infer_artifact::error::ArtifactError;
use infer_core::CoreError;
use infer_models::error::ModelError;
use infer_ops::error::OpsError;
use infer_text::error::TextError;
use thiserror::Error;

pub type RuntimeResult<T> = Result<T, RuntimeError>;

#[derive(Debug, Error)]
pub enum RuntimeError {
    #[error("core error: {0}")]
    Core(#[from] CoreError),

    #[error("artifact error: {0}")]
    Artifact(#[from] ArtifactError),

    #[error("text error: {0}")]
    Text(#[from] TextError),

    #[error("ops error: {0}")]
    Ops(#[from] OpsError),

    #[error("model error: {0}")]
    Model(#[from] ModelError),

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("invalid runtime option: {0}")]
    InvalidOptions(String),

    #[error("capacity refused: {0}")]
    CapacityRefused(String),

    #[error("request queue is full (capacity {0})")]
    QueueFull(usize),

    #[error("request was cancelled")]
    Cancelled,

    #[error("runtime engine is shutting down")]
    ShuttingDown,

    #[error("corrupt or incompatible persistent prefix cache: {0}")]
    PersistCorrupt(String),

    #[error("speculative state mismatch: {0}")]
    SpeculativeMismatch(String),
}
