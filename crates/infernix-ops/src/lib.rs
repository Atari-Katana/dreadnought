//! Native Rust GPU operators executed via NVRTC `sm_120a` CUDA kernels.

pub mod adapters;
pub mod attention_kv;
pub mod beacon_attn;
pub mod elementwise;
pub mod error;
pub mod ggml;
pub mod kernel_cache;
pub mod kv_quant;
pub mod kv_quant_dev;
pub mod kv_quant_splitk;
pub mod linear;
pub mod linear_attention;
pub mod linear_fused;
pub mod linear_tc;
pub mod lossless;
pub mod mixer_ple;
pub mod mixer_proj;
pub mod moe_sampling;
pub mod norm_rope;
pub mod stream_mix;

pub use error::{OpsError, OpsResult};
pub use kernel_cache::KernelCache;
pub use kv_quant::PagedKvPlanes;
pub use linear::LinearOutDType;
pub use norm_rope::RmsEpilogue;
