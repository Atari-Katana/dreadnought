//! Native Rust Infernix Launcher supervisor, model catalog/downloader, router/proxy,
//! and management backend (`src/launcher/*`).

pub mod ablation_updates;
pub mod args;
pub mod artifact_scan;
pub mod auth;
pub mod default_seed;
mod download_worker;
pub mod downloads;
pub mod error;
pub mod hf_hub;
pub mod management_api;
pub mod management_extra;
pub mod proxy;
pub mod public_api;
pub mod routing;
pub mod server;
pub mod settings_patch;
pub mod state;
pub mod store;
pub mod supervisor;
pub mod telemetry;
pub mod tuning_api;
pub mod types;
