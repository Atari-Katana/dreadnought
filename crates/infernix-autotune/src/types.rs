//! Shared configuration, error, hardware measurement, and registry types for `infernix-autotune`.

use std::path::PathBuf;

use infernix_core::cuda::{CudaContext, CudaStream};
use infernix_core::tuning::{
    HardwareFingerprint, TunerMeasurement, TuningConfig, TuningDomain, TuningProfile,
};
use infernix_ops::KernelCache;
use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum AutotuneError {
    #[error("core error: {0}")]
    Core(#[from] infernix_core::CoreError),
    #[error("ops error: {0}")]
    Ops(#[from] infernix_ops::OpsError),
    #[error("model error: {0}")]
    Model(#[from] infernix_models::ModelError),
    #[error("runtime error: {0}")]
    Runtime(#[from] infernix_runtime::error::RuntimeError),
    #[error("text error: {0}")]
    Text(#[from] infernix_text::TextError),
    #[error("media error: {0}")]
    Media(#[from] infernix_media::MediaError),
    #[error("artifact error: {0}")]
    Artifact(#[from] infernix_artifact::ArtifactError),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("invalid autotune argument: {0}")]
    InvalidArgument(String),
    #[error("verification failed for {tuner_id}: {reason}")]
    VerificationFailed { tuner_id: String, reason: String },
}

pub type AutotuneResult<T> = Result<T, AutotuneError>;

/// Search thoroughness mode balancing runtime against candidate sweep breadth.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TuneMode {
    Quick,
    Standard,
    Exhaustive,
}

impl TuneMode {
    pub fn parse(s: &str) -> AutotuneResult<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "quick" => Ok(Self::Quick),
            "standard" => Ok(Self::Standard),
            "exhaustive" => Ok(Self::Exhaustive),
            other => Err(AutotuneError::InvalidArgument(format!(
                "unknown --mode '{other}' (expected quick|standard|exhaustive)"
            ))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Quick => "quick",
            Self::Standard => "standard",
            Self::Exhaustive => "exhaustive",
        }
    }

    pub fn warmup_iters(self) -> (usize, usize) {
        match self {
            Self::Quick => (2, 5),
            Self::Standard => (3, 10),
            Self::Exhaustive => (5, 16),
        }
    }
}

/// Request parameters controlling a full or scoped autotuning pass.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AutotuneRequest {
    pub mode: TuneMode,
    pub device: i32,
    pub domains: Vec<TuningDomain>,
    pub keys: Vec<String>,
    pub model_path: Option<PathBuf>,
    pub output_path: Option<PathBuf>,
    pub dry_run: bool,
}

impl Default for AutotuneRequest {
    fn default() -> Self {
        Self {
            mode: TuneMode::Standard,
            device: 0,
            domains: Vec::new(),
            keys: Vec::new(),
            model_path: None,
            output_path: None,
            dry_run: false,
        }
    }
}

/// Empirical hardware probes captured once per autotune session.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardwareMeasurements {
    pub fingerprint: HardwareFingerprint,
    pub vram_free_bytes: u64,
    pub ram_free_bytes: u64,
    pub hbm_d2d_gbps: f64,
    pub pcie_h2d_bps: f64,
    pub pcie_d2h_bps: f64,
    pub pcie_transfer_batch_s: f64,
    pub pcie_latency_us: f64,
    pub ssd_seq_bps: f64,
    pub ssd_direct_bps: f64,
    pub ssd_batch_s: f64,
    pub cpu_dot_us_per_col: f64,
    pub cpu_dispatch_base_us: f64,
    pub gpu_mma_per_col_us: f64,
    pub gpu_prefill_token_s: f64,
}

/// Live kernel cache, stream, and CUDA context shared across GPU tuners.
pub struct GpuRuntime {
    pub cache: KernelCache,
    pub stream: CudaStream,
    // Keep `ctx` last so `cache` and `stream` drop before primary context release.
    pub ctx: CudaContext,
}

/// Shared execution state passed to every stage tuner.
pub struct TunerContext {
    pub mode: TuneMode,
    pub hw: HardwareMeasurements,
    pub gpu: GpuRuntime,
    pub model_path: Option<PathBuf>,
    pub filter_keys: Vec<String>,
}

/// Complete report emitted by [`crate::run_autotune`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AutotuneReport {
    pub profile: TuningProfile,
    pub hardware_measurements: HardwareMeasurements,
    pub executed_tuners: Vec<String>,
    pub elapsed_ms: f64,
    pub saved_path: Option<PathBuf>,
    pub dry_run: bool,
}

/// Function pointer invoked by the orchestrator for each registered `tuner_id`.
pub type TunerFn = fn(&TunerContext, &mut TuningConfig) -> AutotuneResult<TunerMeasurement>;

/// Registry descriptor pairing a canonical `tuner_id` with its domain and implementation.
#[derive(Clone, Copy)]
pub struct RegisteredTuner {
    pub tuner_id: &'static str,
    pub domain: TuningDomain,
    pub run: TunerFn,
}

pub(crate) fn keys_for_tuner(tuner_id: &str) -> Vec<String> {
    infernix_core::tuning::all_descriptors()
        .iter()
        .filter(|d| d.tuner_id == tuner_id)
        .map(|d| d.key.to_owned())
        .collect()
}

pub(crate) fn key_selected(ctx: &TunerContext, key: &str) -> bool {
    ctx.filter_keys.is_empty() || ctx.filter_keys.iter().any(|k| k == key)
}
