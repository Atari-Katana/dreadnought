//! Strict HuggingFace PEFT LoRA adapter loader (`src/artifact/peft_lora.cpp`).

use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use regex::Regex;
use serde_json::Value;

use crate::error::{ArtifactError, ArtifactResult};
use crate::json_strict::parse_json;
use crate::safetensors::{SafetensorsDType, SafetensorsFile};

const BASE_PREFIX: &str = "base_model.model.";
const LORA_A_SUFFIX: &str = ".lora_A.weight";
const LORA_B_SUFFIX: &str = ".lora_B.weight";

/// One paired LoRA `(A, B)` module update for a named base model projection.
#[derive(Debug, Clone)]
pub struct PeftLoraModule {
    pub module_path: String,
    pub rank: u64,
    pub alpha: f64,
    pub scale: f64,
    pub dtype: SafetensorsDType,
    pub in_features: u64,
    pub out_features: u64,
    /// Raw LE bytes `[rank, in_features]`
    pub lora_a_raw: Vec<u8>,
    /// Raw LE bytes `[out_features, rank]`
    pub lora_b_raw: Vec<u8>,
}

/// Validated PEFT LoRA adapter loaded from `adapter_config.json` + `adapter_model.safetensors`.
#[derive(Debug, Clone)]
pub struct PeftLoraAdapter {
    pub default_rank: u64,
    pub default_alpha: f64,
    pub use_rslora: bool,
    pub dtype: SafetensorsDType,
    pub modules: BTreeMap<String, PeftLoraModule>,
}

impl PeftLoraAdapter {
    /// Loads a PEFT LoRA adapter from a directory or `adapter_config.json` path.
    /// Rejects `.gguf`, DoRA, biases, `modules_to_save`, mixed dtypes, and unsupported PEFT options.
    pub fn load(path: &Path) -> ArtifactResult<Self> {
        if path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
        {
            return Err(ArtifactError::InvalidArtifact(
                "GGUF LoRA adapters are not supported; expected HuggingFace PEFT directory".into(),
            ));
        }

        let (dir, config_path): (PathBuf, PathBuf) = if path.is_dir() {
            (path.to_path_buf(), path.join("adapter_config.json"))
        } else {
            let parent = path.parent().unwrap_or_else(|| Path::new("."));
            (parent.to_path_buf(), path.to_path_buf())
        };

        let cfg_text = fs::read_to_string(&config_path).map_err(|e| {
            ArtifactError::InvalidArtifact(format!(
                "cannot read PEFT adapter_config.json at {}: {e}",
                config_path.display()
            ))
        })?;
        let cfg_val = parse_json(&cfg_text, "adapter_config.json")?;
        let cfg = cfg_val.as_object().ok_or_else(|| {
            ArtifactError::InvalidArtifact("adapter_config.json must be a JSON object".into())
        })?;

        validate_peft_config(cfg)?;

        let default_rank = cfg
            .get("r")
            .and_then(Value::as_u64)
            .filter(|&r| r > 0)
            .ok_or_else(|| {
                ArtifactError::InvalidArtifact("adapter_config missing positive 'r'".into())
            })?;
        let default_alpha = cfg
            .get("lora_alpha")
            .and_then(Value::as_f64)
            .filter(|a| a.is_finite() && *a > 0.0)
            .ok_or_else(|| {
                ArtifactError::InvalidArtifact(
                    "adapter_config missing positive 'lora_alpha'".into(),
                )
            })?;
        let use_rslora = cfg
            .get("use_rslora")
            .and_then(Value::as_bool)
            .unwrap_or(false);

        let rank_rules = compile_pattern_u64(cfg.get("rank_pattern"), "rank_pattern")?;
        let alpha_rules = compile_pattern_f64(cfg.get("alpha_pattern"), "alpha_pattern")?;

        let weights_path = dir.join("adapter_model.safetensors");
        let st = SafetensorsFile::open(&weights_path)?;

        let mut a_names = HashSet::new();
        let mut b_names = HashSet::new();
        for name in st.tensors().keys() {
            if let Some(rest) = name.strip_prefix(BASE_PREFIX) {
                if let Some(mod_path) = rest.strip_suffix(LORA_A_SUFFIX) {
                    if mod_path.is_empty() {
                        return Err(ArtifactError::InvalidArtifact(format!(
                            "empty module path in '{name}'"
                        )));
                    }
                    a_names.insert(mod_path.to_owned());
                    continue;
                }
                if let Some(mod_path) = rest.strip_suffix(LORA_B_SUFFIX) {
                    if mod_path.is_empty() {
                        return Err(ArtifactError::InvalidArtifact(format!(
                            "empty module path in '{name}'"
                        )));
                    }
                    b_names.insert(mod_path.to_owned());
                    continue;
                }
            }
            return Err(ArtifactError::InvalidArtifact(format!(
                "unsupported LoRA tensor key '{name}' (expected {BASE_PREFIX}<module>.lora_A/B.weight)"
            )));
        }

        if a_names != b_names || a_names.is_empty() {
            return Err(ArtifactError::InvalidArtifact(
                "LoRA adapter has unpaired or empty lora_A / lora_B weights".into(),
            ));
        }

        let mut modules = BTreeMap::new();
        let mut common_dtype: Option<SafetensorsDType> = None;

        let mut sorted_mods: Vec<String> = a_names.into_iter().collect();
        sorted_mods.sort();

        for mod_path in sorted_mods {
            let a_key = format!("{BASE_PREFIX}{mod_path}{LORA_A_SUFFIX}");
            let b_key = format!("{BASE_PREFIX}{mod_path}{LORA_B_SUFFIX}");
            let ta = st.tensor(&a_key)?;
            let tb = st.tensor(&b_key)?;

            if !matches!(
                ta.dtype,
                SafetensorsDType::BF16 | SafetensorsDType::F16 | SafetensorsDType::F32
            ) || ta.dtype != tb.dtype
            {
                return Err(ArtifactError::InvalidArtifact(format!(
                    "{mod_path}: unsupported or mismatched lora_A/lora_B dtypes ({:?} vs {:?})",
                    ta.dtype, tb.dtype
                )));
            }
            if let Some(prev) = common_dtype {
                if prev != ta.dtype {
                    return Err(ArtifactError::InvalidArtifact(format!(
                        "{mod_path}: mixed LoRA dtypes in adapter ({:?} vs {:?})",
                        prev, ta.dtype
                    )));
                }
            } else {
                common_dtype = Some(ta.dtype);
            }

            let rank = resolve_rule(&rank_rules, &mod_path).unwrap_or(default_rank);
            let alpha = resolve_rule(&alpha_rules, &mod_path).unwrap_or(default_alpha);

            if ta.shape.len() != 2 || tb.shape.len() != 2 {
                return Err(ArtifactError::InvalidArtifact(format!(
                    "{mod_path}: lora_A and lora_B must be rank-2 matrices"
                )));
            }
            let (a_rows, in_features) = (ta.shape[0], ta.shape[1]);
            let (out_features, b_cols) = (tb.shape[0], tb.shape[1]);
            if a_rows != rank || b_cols != rank || in_features == 0 || out_features == 0 {
                return Err(ArtifactError::InvalidArtifact(format!(
                    "{mod_path}: shape mismatch for rank={rank}: A={:?}, B={:?}",
                    ta.shape, tb.shape
                )));
            }

            let scale = if use_rslora {
                alpha / (rank as f64).sqrt()
            } else {
                alpha / (rank as f64)
            };

            let lora_a_raw = st.read_raw(&a_key)?;
            let lora_b_raw = st.read_raw(&b_key)?;

            modules.insert(
                mod_path.clone(),
                PeftLoraModule {
                    module_path: mod_path,
                    rank,
                    alpha,
                    scale,
                    dtype: ta.dtype,
                    in_features,
                    out_features,
                    lora_a_raw,
                    lora_b_raw,
                },
            );
        }

        Ok(Self {
            default_rank,
            default_alpha,
            use_rslora,
            dtype: common_dtype.expect("non-empty modules"),
            modules,
        })
    }
}

fn validate_peft_config(cfg: &serde_json::Map<String, Value>) -> ArtifactResult<()> {
    if let Some(peft_type) = cfg.get("peft_type").and_then(Value::as_str)
        && peft_type != "LORA"
    {
        return Err(ArtifactError::InvalidArtifact(format!(
            "unsupported peft_type '{peft_type}' (only LORA is supported)"
        )));
    }
    let true_flags = [
        "use_dora",
        "lora_bias",
        "fan_in_fan_out",
        "use_qalora",
        "use_bdlora",
    ];
    for key in true_flags {
        if cfg.get(key).and_then(Value::as_bool) == Some(true) {
            return Err(ArtifactError::InvalidArtifact(format!(
                "unsupported PEFT LoRA option '{key}: true'"
            )));
        }
    }
    if let Some(bias) = cfg.get("bias").and_then(Value::as_str)
        && bias != "none"
    {
        return Err(ArtifactError::InvalidArtifact(format!(
            "unsupported LoRA bias mode '{bias}' (must be 'none')"
        )));
    }
    let non_null_refusals = [
        "layer_replication",
        "alora_invocation_tokens",
        "target_parameters",
        "trainable_token_indices",
        "megatron_config",
    ];
    for key in non_null_refusals {
        if let Some(val) = cfg.get(key)
            && !val.is_null()
            && !val.as_array().is_some_and(Vec::is_empty)
        {
            return Err(ArtifactError::InvalidArtifact(format!(
                "unsupported PEFT LoRA field '{key}'"
            )));
        }
    }
    if let Some(mts) = cfg.get("modules_to_save")
        && !mts.is_null()
        && !mts.as_array().is_some_and(Vec::is_empty)
    {
        return Err(ArtifactError::InvalidArtifact(
            "modules_to_save is not supported in Infernix LoRA".into(),
        ));
    }
    for (key, val) in cfg {
        if key.ends_with("_config") && !val.is_null() {
            return Err(ArtifactError::InvalidArtifact(format!(
                "unsupported nested PEFT config '{key}'"
            )));
        }
    }
    Ok(())
}

fn compile_pattern_u64(val: Option<&Value>, label: &str) -> ArtifactResult<Vec<(Regex, u64)>> {
    let Some(v) = val else { return Ok(Vec::new()) };
    if v.is_null() {
        return Ok(Vec::new());
    }
    let map = v
        .as_object()
        .ok_or_else(|| ArtifactError::InvalidArtifact(format!("{label} must be an object")))?;
    let mut rules = Vec::with_capacity(map.len());
    for (k, rv) in map {
        let r = rv.as_u64().filter(|&x| x > 0).ok_or_else(|| {
            ArtifactError::InvalidArtifact(format!("{label}.{k} must be positive u64"))
        })?;
        let re = compile_suffix_regex(k, label)?;
        rules.push((re, r));
    }
    Ok(rules)
}

fn compile_pattern_f64(val: Option<&Value>, label: &str) -> ArtifactResult<Vec<(Regex, f64)>> {
    let Some(v) = val else { return Ok(Vec::new()) };
    if v.is_null() {
        return Ok(Vec::new());
    }
    let map = v
        .as_object()
        .ok_or_else(|| ArtifactError::InvalidArtifact(format!("{label} must be an object")))?;
    let mut rules = Vec::with_capacity(map.len());
    for (k, av) in map {
        let a = av
            .as_f64()
            .filter(|x| x.is_finite() && *x > 0.0)
            .ok_or_else(|| {
                ArtifactError::InvalidArtifact(format!("{label}.{k} must be positive finite f64"))
            })?;
        let re = compile_suffix_regex(k, label)?;
        rules.push((re, a));
    }
    Ok(rules)
}

fn compile_suffix_regex(pattern: &str, label: &str) -> ArtifactResult<Regex> {
    let anchored = format!(r"^(?:.*\.)?(?:{pattern})$");
    Regex::new(&anchored).map_err(|e| {
        ArtifactError::InvalidArtifact(format!("{label}: invalid pattern '{pattern}': {e}"))
    })
}

fn resolve_rule<T: Copy>(rules: &[(Regex, T)], module_path: &str) -> Option<T> {
    rules
        .iter()
        .find_map(|(re, val)| re.is_match(module_path).then_some(*val))
}
