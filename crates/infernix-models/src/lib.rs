//! Model configuration parsers, parameter binders, GPU forward executors,
//! ablation refusal-cut gates, Qwen4 PLE n-gram hashing, and ViT vision tower.

pub mod ablate;
pub mod attn_layer;
pub mod beacon_forward;
pub mod beacon_weights;
pub mod config_json;
pub mod drafter_block;
pub mod drafter_config;
pub mod drafter_forward;
pub mod drafter_kernels;
pub mod drafter_tail;
pub mod drafter_taps;
pub mod drafter_taps_ext;
pub mod drafter_weights;
pub mod error;
pub mod forward_scratch;
pub mod gdn_layer;
pub mod gpu_exec;
pub mod inkling2_config;
pub mod inkling2_forward;
pub mod inkling2_weights;
pub(crate) mod kv_dispatch;
pub mod kv_evict;
pub mod kv_snapshot;
pub mod kv_state;
pub mod load_options;
pub mod mlp_dispatch;
pub mod moe_dispatch;
pub mod qwen3_5_config;
pub mod qwen3_5_forward;
pub mod qwen3_5_graph;
pub mod qwen3_5_weights;
pub mod qwen4_config;
pub mod qwen4_forward;
pub mod qwen4_ngram;
pub mod qwen4_weights;
pub mod registry;
pub mod vision;
pub mod vision_weights;
pub mod weight_placement;
pub mod weights_loader;
pub(crate) mod weights_stream;

pub use error::{ModelError, ModelResult};
pub use registry::{Architecture, architecture_name, resolve_architecture};
