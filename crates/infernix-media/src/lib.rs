//! Native Rust multimodal media decoding, bicubic resizing, Vision grid
//! preprocessing, optional PDFium rasterization, and base64/file acquisition.

pub mod acquire;
pub mod decode;
pub mod error;
pub mod pdf;
pub mod resize;
pub mod vision_preprocess;

pub use error::{MediaError, MediaResult};
