//! Error types for configuration parsing, CLI flags, and product logging.

use infernix_runtime::error::RuntimeError;
use thiserror::Error;

pub type ProductResult<T> = Result<T, ProductError>;

#[derive(Debug, Error)]
pub enum ProductError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("runtime error: {0}")]
    Runtime(#[from] RuntimeError),

    #[error("invalid argument: {0}")]
    InvalidArgument(String),

    #[error("config error: {0}")]
    Config(String),
}
