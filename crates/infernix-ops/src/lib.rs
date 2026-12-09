//! Native Rust GPU operators executed via NVRTC `sm_120a` CUDA kernels.

pub mod attention_kv;
pub mod elementwise;
pub mod error;
pub mod kernel_cache;
pub mod linear;
pub mod linear_attention;
pub mod moe_sampling;
pub mod norm_rope;

pub use error::{OpsError, OpsResult};
pub use kernel_cache::KernelCache;
pub use linear::LinearOutDType;
pub use norm_rope::RmsEpilogue;
