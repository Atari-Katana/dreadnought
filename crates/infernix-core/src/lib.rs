//! Native Rust core primitives for Infernix: CUDA Driver/NVRTC/VMM/Graphs,
//! host memory and direct I/O, tensor/weight layouts, KV cache geometry/pooling,
//! and XXH64/XXH3 content hashing.

pub mod arena;
pub mod content_hash;
pub mod cuda;
pub mod direct_io;
pub mod dtype;
pub mod error;
pub mod ggml;
pub mod host_system;
pub mod kv_format;
pub mod paged_kv;
pub mod tensor;
pub mod tuning;
pub mod weight;
pub mod weight_geometry;

pub use error::{CoreError, CoreResult};
