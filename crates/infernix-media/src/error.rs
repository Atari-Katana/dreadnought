//! Error taxonomy for image/video decoding, bicubic resizing, PDF rasterization, and media acquisition.

use thiserror::Error;

/// Result alias for `infernix-media` operations.
pub type MediaResult<T> = Result<T, MediaError>;

/// Errors returned by media inspection, decoding, resizing, PDF, or acquisition paths.
#[derive(Debug, Error)]
pub enum MediaError {
    /// Source byte length, pixel count, or frame limit exceeded policy budget.
    #[error("media budget exceeded: {0}")]
    BudgetExceeded(String),

    /// Corrupt, truncated, unsupported, or invalid media payload.
    #[error("invalid media input: {0}")]
    InvalidInput(String),

    /// Optional PDFium shared library was not found on the system.
    #[error("PDFium unavailable: {0}")]
    PdfUnavailable(String),

    /// PDF requires a password or uses an unsupported security handler.
    #[error("encrypted PDF: {0}")]
    PdfEncrypted(String),

    /// PDF page count exceeds caller limit.
    #[error("PDF has {actual} pages (limit {limit})")]
    TooManyPages { actual: u32, limit: u32 },

    /// Video probing or frame decoding failed (`ffmpeg`/`ffprobe` binary missing or exited non-zero).
    #[error("video decoding unavailable: {0}")]
    VideoUnavailable(String),

    /// Underlying filesystem or system I/O error.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}
