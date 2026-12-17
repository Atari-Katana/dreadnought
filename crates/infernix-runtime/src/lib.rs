//! Infernix runtime crate: scheduling, hybrid prefix caching, expert-offload cache control,
//! speculative verification/calibration, GPU KV/GDN snapshots, and multi-lane execution Engine.

pub mod engine;
pub mod engine_worker;
pub mod error;
pub mod expert_frames;
pub mod expert_offload;
pub mod fast_paths;
pub mod kv_capacity;
pub mod lane_beacon;
pub mod lane_exec;
pub mod model_program;
pub mod model_snapshot;
pub mod prefix_hash;
pub mod prefix_index;
pub mod prefix_persist;
pub mod prefix_store;
pub mod prefix_types;
pub mod sampling;
pub mod scheduler;
pub mod speculative;
pub mod types;
