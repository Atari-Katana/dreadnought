//! Validated Activation Beacon sidecar loader (`activation-beacon-v1` Safetensors).
//!
//! Stores the learnable `<b_token>` embedding `[1, hidden_size]` and per-full-attention-layer
//! `MHA^b` projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`, plus optional Qwen3.5 `gate_proj`,
//! `q_norm`, `k_norm`) converted to little-endian BF16 bytes for GPU upload.

use std::collections::BTreeSet;
use std::path::Path;

use half::bf16;
use serde::{Deserialize, Serialize};

use crate::error::{ArtifactError, ArtifactResult};
use crate::json_strict::parse_json;
use crate::safetensors::{SafetensorsDType, SafetensorsFile};

/// Required Safetensors `__metadata__.format` string for Activation Beacon adapters.
pub const BEACON_SIDECAR_FORMAT: &str = "activation-beacon-v1";

/// Validated metadata configuration embedded in `__metadata__.config`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BeaconSidecarConfig {
    pub architecture: String,
    pub hidden_size: usize,
    pub num_attention_layers: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub default_interval: usize,
    pub supported_ratios: Vec<usize>,
    #[serde(default = "default_true")]
    pub rope_free_beacon_keys: bool,
    #[serde(default = "default_true")]
    pub gated_attention: bool,
    #[serde(default)]
    pub beacon_token_id: Option<u32>,
}

const fn default_true() -> bool {
    true
}

/// Per-full-attention-layer BF16 byte buffers for `MHA^b`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BeaconLayerTensors {
    pub q_proj_bf16: Vec<u8>,
    pub k_proj_bf16: Vec<u8>,
    pub v_proj_bf16: Vec<u8>,
    pub o_proj_bf16: Vec<u8>,
    pub gate_proj_bf16: Option<Vec<u8>>,
    pub q_norm_bf16: Option<Vec<u8>>,
    pub k_norm_bf16: Option<Vec<u8>>,
}

/// Loaded and validated Activation Beacon sidecar ready for GPU upload.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BeaconSidecar {
    pub config: BeaconSidecarConfig,
    /// Little-endian BF16 bytes for `[1, hidden_size]`.
    pub beacon_embedding_bf16: Vec<u8>,
    pub layers: Vec<BeaconLayerTensors>,
}

impl BeaconSidecar {
    /// Opens and strictly validates an `activation-beacon-v1` `.safetensors` adapter.
    pub fn load(path: &Path) -> ArtifactResult<Self> {
        let st = SafetensorsFile::open(path)?;
        let meta = st.metadata();
        let fmt = meta.get("format").ok_or_else(|| {
            ArtifactError::InvalidArtifact("beacon sidecar missing __metadata__.format".into())
        })?;
        if fmt != BEACON_SIDECAR_FORMAT {
            return Err(ArtifactError::UnsupportedVersion(format!(
                "expected beacon sidecar format '{BEACON_SIDECAR_FORMAT}', got '{fmt}'"
            )));
        }
        let cfg_raw = meta.get("config").ok_or_else(|| {
            ArtifactError::InvalidArtifact("beacon sidecar missing __metadata__.config".into())
        })?;
        let cfg_val = parse_json(cfg_raw, "beacon_sidecar.config")?;
        let config: BeaconSidecarConfig = serde_json::from_value(cfg_val).map_err(|e| {
            ArtifactError::InvalidArtifact(format!("invalid beacon_sidecar.config: {e}"))
        })?;
        validate_config(&config)?;

        let mut seen = BTreeSet::new();
        let h = config.hidden_size as u64;
        let qw = (config.num_heads * config.head_dim) as u64;
        let kw = (config.num_kv_heads * config.head_dim) as u64;
        let hd = config.head_dim as u64;

        let beacon_embedding_bf16 = read_bf16_checked(&st, "beacon_embedding", &[1, h], &mut seen)?;

        let mut layers = Vec::with_capacity(config.num_attention_layers);
        for k in 0..config.num_attention_layers {
            let p = format!("layers.{k}.");
            let q_proj_bf16 =
                read_bf16_checked(&st, &format!("{p}q_proj.weight"), &[qw, h], &mut seen)?;
            let k_proj_bf16 =
                read_bf16_checked(&st, &format!("{p}k_proj.weight"), &[kw, h], &mut seen)?;
            let v_proj_bf16 =
                read_bf16_checked(&st, &format!("{p}v_proj.weight"), &[kw, h], &mut seen)?;
            let o_proj_bf16 =
                read_bf16_checked(&st, &format!("{p}o_proj.weight"), &[h, qw], &mut seen)?;

            let (gate_proj_bf16, q_norm_bf16, k_norm_bf16) = if config.gated_attention {
                (
                    Some(read_bf16_checked(
                        &st,
                        &format!("{p}gate_proj.weight"),
                        &[qw, h],
                        &mut seen,
                    )?),
                    Some(read_bf16_checked(
                        &st,
                        &format!("{p}q_norm.weight"),
                        &[hd],
                        &mut seen,
                    )?),
                    Some(read_bf16_checked(
                        &st,
                        &format!("{p}k_norm.weight"),
                        &[hd],
                        &mut seen,
                    )?),
                )
            } else {
                (None, None, None)
            };

            layers.push(BeaconLayerTensors {
                q_proj_bf16,
                k_proj_bf16,
                v_proj_bf16,
                o_proj_bf16,
                gate_proj_bf16,
                q_norm_bf16,
                k_norm_bf16,
            });
        }

        for extra in st.tensors().keys() {
            if !seen.contains(extra) {
                return Err(ArtifactError::InvalidArtifact(format!(
                    "beacon sidecar contains unexpected tensor '{extra}'"
                )));
            }
        }

        Ok(Self {
            config,
            beacon_embedding_bf16,
            layers,
        })
    }
}

fn validate_config(cfg: &BeaconSidecarConfig) -> ArtifactResult<()> {
    if cfg.architecture.trim().is_empty() {
        return Err(ArtifactError::InvalidArtifact(
            "beacon sidecar architecture must be non-empty".into(),
        ));
    }
    if cfg.hidden_size == 0
        || cfg.num_attention_layers == 0
        || cfg.num_heads == 0
        || cfg.num_kv_heads == 0
        || cfg.head_dim == 0
    {
        return Err(ArtifactError::InvalidArtifact(
            "beacon sidecar dimensions must all be positive".into(),
        ));
    }
    if !cfg.num_heads.is_multiple_of(cfg.num_kv_heads) {
        return Err(ArtifactError::InvalidArtifact(format!(
            "beacon num_heads ({}) must be divisible by num_kv_heads ({})",
            cfg.num_heads, cfg.num_kv_heads
        )));
    }
    if !cfg.head_dim.is_multiple_of(2) {
        return Err(ArtifactError::InvalidArtifact(format!(
            "beacon head_dim ({}) must be even",
            cfg.head_dim
        )));
    }
    if cfg.default_interval == 0 {
        return Err(ArtifactError::InvalidArtifact(
            "beacon default_interval must be >= 1".into(),
        ));
    }
    if cfg.supported_ratios.is_empty() || cfg.supported_ratios.iter().any(|&r| r < 2) {
        return Err(ArtifactError::InvalidArtifact(
            "beacon supported_ratios must be non-empty with every ratio >= 2".into(),
        ));
    }
    Ok(())
}

fn read_bf16_checked(
    st: &SafetensorsFile,
    name: &str,
    expected_shape: &[u64],
    seen: &mut BTreeSet<String>,
) -> ArtifactResult<Vec<u8>> {
    let info = st.tensor(name)?;
    if info.shape.as_slice() != expected_shape {
        return Err(ArtifactError::InvalidArtifact(format!(
            "{name}: shape {:?} != expected {:?}",
            info.shape, expected_shape
        )));
    }
    let bytes = match info.dtype {
        SafetensorsDType::BF16 => {
            let raw = st.read_raw(name)?;
            for (idx, chunk) in raw.as_chunks::<2>().0.iter().enumerate() {
                let v = bf16::from_le_bytes(*chunk).to_f32();
                if !v.is_finite() {
                    return Err(ArtifactError::InvalidArtifact(format!(
                        "{name}: non-finite BF16 value at index {idx}"
                    )));
                }
            }
            raw
        }
        SafetensorsDType::F32 | SafetensorsDType::F16 | SafetensorsDType::F64 => {
            let vals = st.read_f32(name)?;
            let mut out = Vec::with_capacity(vals.len() * 2);
            for (idx, v) in vals.into_iter().enumerate() {
                if !v.is_finite() {
                    return Err(ArtifactError::InvalidArtifact(format!(
                        "{name}: non-finite float value at index {idx}"
                    )));
                }
                out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
            }
            out
        }
        other => {
            return Err(ArtifactError::InvalidArtifact(format!(
                "{name}: unsupported dtype {other:?} (expected BF16/F16/F32/F64)"
            )));
        }
    };
    seen.insert(name.to_owned());
    Ok(bytes)
}
