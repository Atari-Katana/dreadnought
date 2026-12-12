//! Validated directional ablation sidecar loader and FP64 gate scorer
//! (`src/artifact/ablate_sidecar.cpp`, format `ablate-direction-v3`).

use std::path::Path;

use serde_json::{Map, Value};

use crate::error::{ArtifactError, ArtifactResult};
use crate::json_strict::parse_json;
use crate::safetensors::SafetensorsFile;

/// Required Safetensors `__metadata__.format` value for Infernix ablation sidecars.
pub const ABLATE_SIDECAR_FORMAT: &str = "ablate-direction-v3";

/// Upper bound on directional projection scale `alpha`.
pub const ALPHA_MAX: f64 = 4.0;

/// Minimum raw L2 norm tolerated before normalizing an ablation direction vector.
pub const MIN_NORM: f64 = 0.5;

/// L2 unit-norm tolerance required for a learned `gate` vector.
pub const GATE_UNIT_TOLERANCE: f64 = 1e-5;

/// One normalized ablation lane (`per_layer`, `attn_per_layer`, or `mlp_per_layer`).
#[derive(Debug, Clone, PartialEq)]
pub struct AblateLane {
    pub alphas: Vec<f64>,
    pub shared: bool,
}

/// Optional FP64 linear gate configuration attached to an ablation sidecar.
#[derive(Debug, Clone, PartialEq)]
pub struct AblateGate {
    /// Unit vector `[hidden_size]` in exact FP64.
    pub direction: Vec<f64>,
    pub threshold: f64,
    pub slope: f64,
}

/// Validated `ablate-direction-v3` sidecar (`direction` per-layer or shared + optional `gate`).
#[derive(Debug, Clone, PartialEq)]
pub struct AblateSidecar {
    pub hidden_size: usize,
    pub num_layers: usize,
    /// Unit vectors `[num_layers][hidden_size]` (if `[hidden_size]`, broadcast across `num_layers`).
    pub directions: Vec<Vec<f64>>,
    pub shared_direction: bool,
    pub alpha_per_layer: Option<AblateLane>,
    pub alpha_attn_per_layer: Option<AblateLane>,
    pub alpha_mlp_per_layer: Option<AblateLane>,
    pub generation: Option<String>,
    pub artifact_id: Option<String>,
    pub gate: Option<AblateGate>,
}

impl AblateSidecar {
    /// Loads and validates an `ablate-direction-v3` `.safetensors` file.
    pub fn load(path: &Path, model_layers: Option<usize>) -> ArtifactResult<Self> {
        let st = SafetensorsFile::open(path)?;
        let meta = st.metadata();
        for key in meta.keys() {
            if key != "format" && key != "config" {
                return Err(ArtifactError::InvalidArtifact(format!(
                    "ablate sidecar unexpected metadata key '{key}'"
                )));
            }
        }
        let fmt = meta.get("format").ok_or_else(|| {
            ArtifactError::InvalidArtifact("ablate sidecar missing format".into())
        })?;
        if fmt != ABLATE_SIDECAR_FORMAT {
            return Err(ArtifactError::UnsupportedVersion(format!(
                "expected ablation format '{ABLATE_SIDECAR_FORMAT}', got '{fmt}'"
            )));
        }
        let cfg_raw = meta.get("config").ok_or_else(|| {
            ArtifactError::InvalidArtifact("ablate sidecar missing config".into())
        })?;
        let cfg_val = parse_json(cfg_raw, "ablate_sidecar.config")?;
        let cfg = cfg_val.as_object().ok_or_else(|| {
            ArtifactError::InvalidArtifact("ablate_sidecar config must be JSON object".into())
        })?;

        let allowed_cfg = [
            "alpha_per_layer",
            "alpha_attn_per_layer",
            "alpha_mlp_per_layer",
            "generation",
            "artifact_id",
            "gate",
            "gate_fit",
        ];
        for key in cfg.keys() {
            if !allowed_cfg.contains(&key.as_str()) {
                return Err(ArtifactError::InvalidArtifact(format!(
                    "ablate sidecar unexpected config key '{key}'"
                )));
            }
        }

        for tname in st.tensors().keys() {
            if tname != "direction" && tname != "gate" {
                return Err(ArtifactError::InvalidArtifact(format!(
                    "ablate sidecar unexpected tensor '{tname}'"
                )));
            }
        }

        let dir_tensor = st.tensor("direction")?;
        let dir_vals = st.read_f32("direction")?;
        let (shared_direction, num_layers, hidden_size) = match dir_tensor.shape.as_slice() {
            &[h] if h > 0 => (true, model_layers.unwrap_or(1), h as usize),
            &[l, h] if l > 0 && h > 0 => {
                if let Some(exp_l) = model_layers
                    && l as usize != exp_l
                {
                    return Err(ArtifactError::InvalidArtifact(format!(
                        "direction layers ({l}) != expected model layers ({exp_l})"
                    )));
                }
                (false, l as usize, h as usize)
            }
            other => {
                return Err(ArtifactError::InvalidArtifact(format!(
                    "direction tensor shape {other:?} must be [H] or [L, H]"
                )));
            }
        };

        let raw_rows = if shared_direction { 1 } else { num_layers };
        let mut unit_rows = Vec::with_capacity(raw_rows);
        for row in 0..raw_rows {
            let slice = &dir_vals[row * hidden_size..(row + 1) * hidden_size];
            unit_rows.push(normalize_direction(slice, &format!("direction[{row}]"))?);
        }
        let directions = if shared_direction {
            vec![unit_rows[0].clone(); num_layers]
        } else {
            unit_rows
        };

        let alpha_per_layer = parse_alpha_lane(cfg, "alpha_per_layer", num_layers)?;
        let alpha_attn_per_layer = parse_alpha_lane(cfg, "alpha_attn_per_layer", num_layers)?;
        let alpha_mlp_per_layer = parse_alpha_lane(cfg, "alpha_mlp_per_layer", num_layers)?;
        let generation = cfg
            .get("generation")
            .and_then(Value::as_str)
            .map(str::to_owned);
        let artifact_id = cfg
            .get("artifact_id")
            .and_then(Value::as_str)
            .map(str::to_owned);

        let gate = if st.tensors().contains_key("gate") {
            let gt = st.tensor("gate")?;
            if gt.shape.as_slice() != [hidden_size as u64] {
                return Err(ArtifactError::InvalidArtifact(format!(
                    "gate shape {:?} != [{hidden_size}]",
                    gt.shape
                )));
            }
            let g_f32 = st.read_f32("gate")?;
            let g_f64: Vec<f64> = g_f32.iter().map(|&x| f64::from(x)).collect();
            let norm = l2_norm_f64(&g_f64)?;
            let gate_tol = infernix_core::tuning::active_tuning()
                .artifact
                .ablate_gate_unit_tolerance;
            if (norm - 1.0).abs() > gate_tol {
                return Err(ArtifactError::InvalidArtifact(format!(
                    "ablate gate norm {norm} deviates from unit length (> {gate_tol})"
                )));
            }
            let threshold = cfg
                .get("gate")
                .and_then(Value::as_object)
                .and_then(|m| m.get("threshold"))
                .and_then(Value::as_f64)
                .unwrap_or(0.0);
            let slope = cfg
                .get("gate")
                .and_then(Value::as_object)
                .and_then(|m| m.get("slope"))
                .and_then(Value::as_f64)
                .unwrap_or(1.0);
            Some(AblateGate {
                direction: g_f64,
                threshold,
                slope,
            })
        } else {
            None
        };

        Ok(Self {
            hidden_size,
            num_layers,
            directions,
            shared_direction,
            alpha_per_layer,
            alpha_attn_per_layer,
            alpha_mlp_per_layer,
            generation,
            artifact_id,
            gate,
        })
    }

    /// Computes exact FP64 linear gate projection score `dot(hidden, gate.direction)` (or `0.0` if ungated).
    pub fn score_gate_f64(&self, hidden: &[f32]) -> ArtifactResult<f64> {
        let Some(ref gate) = self.gate else {
            return Ok(0.0);
        };
        if hidden.len() != self.hidden_size {
            return Err(ArtifactError::InvalidArtifact(format!(
                "gate input length {} != hidden_size {}",
                hidden.len(),
                self.hidden_size
            )));
        }
        let mut dot = 0.0f64;
        for (&x, &w) in hidden.iter().zip(gate.direction.iter()) {
            dot += f64::from(x) * w;
        }
        Ok(dot)
    }
}

fn l2_norm_f64(vec: &[f64]) -> ArtifactResult<f64> {
    let mut sum_sq = 0.0f64;
    for &x in vec {
        if !x.is_finite() {
            return Err(ArtifactError::InvalidArtifact(
                "non-finite value in ablation vector".into(),
            ));
        }
        sum_sq += x * x;
    }
    Ok(sum_sq.sqrt())
}

fn normalize_direction(vals: &[f32], label: &str) -> ArtifactResult<Vec<f64>> {
    let f64s: Vec<f64> = vals.iter().map(|&v| f64::from(v)).collect();
    let norm = l2_norm_f64(&f64s)?;
    let min_norm = infernix_core::tuning::active_tuning()
        .artifact
        .ablate_min_norm;
    if norm < min_norm {
        return Err(ArtifactError::InvalidArtifact(format!(
            "{label}: direction L2 norm {norm} < minimum {min_norm}"
        )));
    }
    Ok(f64s.into_iter().map(|x| x / norm).collect())
}

fn parse_alpha_lane(
    cfg: &Map<String, Value>,
    key: &str,
    num_layers: usize,
) -> ArtifactResult<Option<AblateLane>> {
    let Some(val) = cfg.get(key) else {
        return Ok(None);
    };
    if let Some(scalar) = val.as_f64() {
        validate_alpha(scalar, key)?;
        return Ok(Some(AblateLane {
            alphas: vec![scalar; num_layers],
            shared: true,
        }));
    }
    let arr = val
        .as_array()
        .ok_or_else(|| ArtifactError::InvalidArtifact(format!("{key} must be number or array")))?;
    if arr.len() != num_layers {
        return Err(ArtifactError::InvalidArtifact(format!(
            "{key} length {} != num_layers {num_layers}",
            arr.len()
        )));
    }
    let mut alphas = Vec::with_capacity(arr.len());
    for (i, item) in arr.iter().enumerate() {
        let a = item
            .as_f64()
            .ok_or_else(|| ArtifactError::InvalidArtifact(format!("{key}[{i}] must be float")))?;
        validate_alpha(a, key)?;
        alphas.push(a);
    }
    Ok(Some(AblateLane {
        alphas,
        shared: false,
    }))
}

fn validate_alpha(alpha: f64, label: &str) -> ArtifactResult<()> {
    let alpha_max = infernix_core::tuning::active_tuning()
        .artifact
        .ablate_alpha_max;
    if !alpha.is_finite() || !(0.0..=alpha_max).contains(&alpha) {
        return Err(ArtifactError::InvalidArtifact(format!(
            "{label}: alpha {alpha} outside [0.0, {alpha_max}]"
        )));
    }
    Ok(())
}
