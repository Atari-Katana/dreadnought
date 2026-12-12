//! Universal empirical autotuner for every tunable configuration knob in Infernix.
//!
//! Covers all 12 workspace domains (197 descriptors across 44 tuner families) using real
//! CUDA event timing, numerical accuracy verification, hardware bandwidth/latency probing,
//! and subsystem microbenchmarks.

pub mod hardware_probe;
pub mod orchestrator;
pub mod stats;
pub mod tuner_core;
pub mod tuner_core_io;
pub mod tuner_data_text;
pub mod tuner_launcher;
pub mod tuner_media;
pub mod tuner_models;
pub mod tuner_ops_dispatch;
pub mod tuner_ops_kernels;
pub mod tuner_ops_kernels_ext;
pub mod tuner_ops_sampling;
pub mod tuner_ops_tc;
pub mod tuner_runtime_cache;
pub mod tuner_runtime_exec;
pub mod tuner_runtime_sched;
pub mod tuner_serving;
pub mod tuner_tools_scripts;
pub mod types;

pub use orchestrator::{registered_tuner_ids, run_autotune};
pub use types::{
    AutotuneError, AutotuneReport, AutotuneRequest, AutotuneResult, GpuRuntime,
    HardwareMeasurements, TuneMode, TunerContext, TunerFn,
};
