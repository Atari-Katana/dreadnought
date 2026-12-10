//! Raw Hugging Face `config.json` auto-detection, validation, and canonical
//! Infernix v3 component config normalization for Qwen3.5 Dense & MoE models.

use serde_json::{Map, Value, json};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerMixer {
    FullAttention,
    LinearAttention,
}

#[derive(Debug, Clone)]
pub struct NormalizedQwen35 {
    pub text_json: Map<String, Value>,
    pub vision_json: Option<Map<String, Value>>,
    pub is_moe: bool,
    pub layer_types: Vec<LayerMixer>,
}

impl NormalizedQwen35 {
    pub fn dim(&self, key: &str) -> u32 {
        self.text_json[key].as_u64().unwrap_or(0) as u32
    }

    pub fn vdim(&self, key: &str) -> u32 {
        self.vision_json
            .as_ref()
            .and_then(|m| m.get(key))
            .and_then(Value::as_u64)
            .unwrap_or(0) as u32
    }
}

pub enum DetectedConfig {
    Passthrough(Value),
    Qwen3_5(NormalizedQwen35),
}

fn arch_is_moe(arch: &str) -> Option<bool> {
    match arch {
        "Qwen3_5ForCausalLM" | "Qwen3_5ForConditionalGeneration" => Some(false),
        "Qwen3_5MoeForCausalLM" | "Qwen3_5MoeForConditionalGeneration" => Some(true),
        _ => None,
    }
}

pub fn is_qwen3_5_convertible(raw: &Value) -> bool {
    if let Some(t) = raw.get("components").and_then(|c| c.get("text")) {
        let a = t["config"]["architectures"]
            .as_array()
            .and_then(|v| v.first());
        return a.and_then(Value::as_str).and_then(arch_is_moe).is_some();
    }
    let Some(arr) = raw["architectures"].as_array().filter(|a| a.len() == 1) else {
        return false;
    };
    let Some(arch) = arr[0].as_str().filter(|a| arch_is_moe(a).is_some()) else {
        return false;
    };
    if raw.get("text_config").is_some()
        || arch.ends_with("ForConditionalGeneration")
        || matches!(raw["model_type"].as_str(), Some("qwen3_5" | "qwen3_5_moe"))
    {
        return true;
    }
    let keys = [
        "layer_types",
        "full_attention_interval",
        "intermediate_size",
        "num_experts",
        "rms_norm_eps",
        "tie_word_embeddings",
    ];
    keys.iter().any(|k| raw.get(*k).is_some())
}

fn copy_u32(
    src: &Value,
    dst: &mut Map<String, Value>,
    key: &str,
    lbl: &str,
) -> Result<u32, String> {
    let n = src
        .get(key)
        .and_then(Value::as_u64)
        .filter(|&v| v > 0)
        .ok_or_else(|| format!("{lbl}.{key}: expected positive integer"))?;
    let v = u32::try_from(n).map_err(|_| format!("{lbl}.{key}: exceeds u32"))?;
    dst.insert(key.into(), json!(v));
    Ok(v)
}

fn pos_f32(val: Option<&Value>, def: Option<f32>, label: &str) -> Result<f32, String> {
    let f = match val {
        Some(v) => v
            .as_f64()
            .ok_or_else(|| format!("{label}: expected real"))? as f32,
        None => def.ok_or_else(|| format!("{label}: missing required real"))?,
    };
    if !f.is_finite() || f <= 0.0 {
        return Err(format!("{label}: expected positive finite FP32"));
    }
    Ok(f)
}

fn check_eq(obj: &Value, key: &str, exp: Value, lbl: &str) -> Result<(), String> {
    if obj.get(key).is_some_and(|v| *v != exp) {
        return Err(format!("{lbl}.{key}: expected {exp}, got {}", obj[key]));
    }
    Ok(())
}

fn normalize_rope(raw: &Value, head_dim: u32) -> Result<Value, String> {
    let mut rope = Map::new();
    for field in ["rope_scaling", "rope_parameters"] {
        let Some(v) = raw.get(field).filter(|v| !v.is_null()) else {
            continue;
        };
        let obj = v
            .as_object()
            .ok_or_else(|| format!("{field}: expected object"))?;
        check_eq(v, "type", json!("default"), field)?;
        check_eq(v, "rope_type", json!("default"), field)?;
        if let Some(fv) = obj.get("factor")
            && (pos_f32(Some(fv), None, "rope.factor")? - 1.0).abs() > 1e-6
        {
            return Err("scaled RoPE factor != 1.0 is not supported".into());
        }
        for (k, item) in obj {
            if rope.get(k).is_some_and(|prev| prev != item) {
                return Err(format!("conflicting RoPE field '{k}'"));
            }
            rope.insert(k.clone(), item.clone());
        }
    }
    check_eq(
        &Value::Object(rope.clone()),
        "mrope_interleaved",
        json!(true),
        "rope",
    )?;
    let get_r = |k: &str| rope.get(k).or_else(|| raw.get(k));
    let partial = pos_f32(
        get_r("partial_rotary_factor"),
        Some(0.25),
        "partial_rotary_factor",
    )?;
    if partial > 1.0 {
        return Err("partial_rotary_factor exceeds 1.0".into());
    }
    let theta = pos_f32(get_r("rope_theta"), Some(10_000_000.0), "rope_theta")?;
    let sec = get_r("mrope_section")
        .and_then(Value::as_array)
        .filter(|a| a.len() == 3)
        .ok_or("mrope_section must contain 3 integers")?;
    let mut s = [0u32; 3];
    for (i, it) in sec.iter().enumerate() {
        let v = it.as_u64().ok_or("mrope_section must be nonnegative")?;
        s[i] = u32::try_from(v).map_err(|_| "mrope_section exceeds u32")?;
    }
    let rotary = ((head_dim as f64) * (partial as f64)) as u32;
    let half = rotary / 2;
    if rotary == 0
        || !rotary.is_multiple_of(2)
        || s.iter().map(|&x| u64::from(x)).sum::<u64>() != u64::from(half)
    {
        return Err("MRoPE sections and rotary width disagree".into());
    }
    let mut counts = [0u32; 3];
    for r in 0..half {
        let ax = if r % 3 == 1 && r < 3 * s[1] {
            1
        } else if r % 3 == 2 && r < 3 * s[2] {
            2
        } else {
            0
        };
        counts[ax] += 1;
    }
    if counts != s {
        return Err("MRoPE sections exceed interleaved axis ranges".into());
    }
    Ok(json!({ "rope_theta": theta, "partial_rotary_factor": partial, "mrope_section": s }))
}

fn normalize_vision(
    vraw: &Value,
    is_moe: bool,
    text_hidden: u32,
) -> Result<Map<String, Value>, String> {
    if !vraw.is_object() {
        return Err("vision_config must be an object".into());
    }
    check_eq(vraw, "in_channels", json!(3), "vision")?;
    check_eq(vraw, "hidden_act", json!("gelu_pytorch_tanh"), "vision")?;
    check_eq(vraw, "deepstack_visual_indexes", json!([]), "vision")?;
    check_eq(vraw, "out_hidden_size", json!(text_hidden), "vision")?;
    let mut out = Map::new();
    out.insert(
        "model_type".into(),
        json!(if is_moe {
            "qwen3_5_moe_vision"
        } else {
            "qwen3_5_vision"
        }),
    );
    for k in [
        "depth",
        "hidden_size",
        "intermediate_size",
        "num_heads",
        "patch_size",
        "temporal_patch_size",
        "spatial_merge_size",
        "num_position_embeddings",
    ] {
        copy_u32(vraw, &mut out, k, "vision")?;
    }
    let h = out["hidden_size"].as_u64().unwrap() as u32;
    let nh = out["num_heads"].as_u64().unwrap() as u32;
    let np = out["num_position_embeddings"].as_u64().unwrap() as u32;
    let side = (f64::from(np)).sqrt() as u32;
    if !h.is_multiple_of(nh) || !(h / nh).is_multiple_of(4) || side * side != np {
        return Err("vision head or square position geometry is invalid".into());
    }
    Ok(out)
}

fn parse_layer_types(tr: &Value, n_layers: u32) -> Result<(Vec<LayerMixer>, Vec<Value>), String> {
    if let Some(v) = tr.get("layer_types").filter(|v| !v.is_null()) {
        let arr = v
            .as_array()
            .filter(|a| a.len() == n_layers as usize)
            .ok_or("layer_types length mismatch")?;
        let (mut kinds, mut strs) = (Vec::with_capacity(arr.len()), Vec::with_capacity(arr.len()));
        for it in arr {
            match it.as_str() {
                Some("full_attention") => {
                    kinds.push(LayerMixer::FullAttention);
                    strs.push(json!("full_attention"));
                }
                Some("linear_attention") => {
                    kinds.push(LayerMixer::LinearAttention);
                    strs.push(json!("linear_attention"));
                }
                _ => return Err("unknown text.layer_types entry".into()),
            }
        }
        return Ok((kinds, strs));
    }
    let iv = if let Some(v) = tr.get("full_attention_interval") {
        u32::try_from(
            v.as_u64()
                .filter(|&x| x > 0)
                .ok_or("full_attention_interval must be positive")?,
        )
        .map_err(|_| "full_attention_interval exceeds u32")?
    } else {
        4
    };
    Ok((0..n_layers)
        .map(|i| {
            if (i + 1).is_multiple_of(iv) {
                (LayerMixer::FullAttention, json!("full_attention"))
            } else {
                (LayerMixer::LinearAttention, json!("linear_attention"))
            }
        })
        .unzip())
}

pub fn detect_and_normalize_config(
    raw: &Value,
    has_vision_weights: bool,
) -> Result<DetectedConfig, String> {
    if !is_qwen3_5_convertible(raw) {
        return Ok(DetectedConfig::Passthrough(raw.clone()));
    }
    let (source, vision_opt) = if let Some(c) = raw.get("components").and_then(Value::as_object) {
        (
            c.get("text")
                .and_then(|t| t.get("config"))
                .ok_or("missing components.text.config")?,
            c.get("vision").and_then(|v| v.get("config")),
        )
    } else {
        (raw, raw.get("vision_config"))
    };
    let arch = source["architectures"]
        .as_array()
        .filter(|a| a.len() == 1)
        .and_then(|a| a[0].as_str())
        .ok_or("architectures must name exactly one implementation")?;
    let is_moe = arch_is_moe(arch).ok_or_else(|| format!("unsupported '{arch}'"))?;
    let tr = source.get("text_config").unwrap_or(source);
    if !tr.is_object() {
        return Err("text_config must be an object".into());
    }
    check_eq(tr, "hidden_act", json!("silu"), "text")?;
    check_eq(tr, "attention_bias", json!(false), "text")?;
    check_eq(tr, "attn_output_gate", json!(true), "text")?;

    let mut out = Map::new();
    out.insert(
        "architectures".into(),
        json!([if is_moe {
            "Qwen3_5MoeForCausalLM"
        } else {
            "Qwen3_5ForCausalLM"
        }]),
    );
    out.insert(
        "model_type".into(),
        json!(if is_moe {
            "qwen3_5_moe_text"
        } else {
            "qwen3_5_text"
        }),
    );
    for k in [
        "hidden_size",
        "vocab_size",
        "num_hidden_layers",
        "max_position_embeddings",
    ] {
        copy_u32(tr, &mut out, k, "text")?;
    }
    let tie = match tr
        .get("tie_word_embeddings")
        .or_else(|| source.get("tie_word_embeddings"))
    {
        Some(v) => v.as_bool().ok_or("tie_word_embeddings must be boolean")?,
        None => false,
    };
    out.insert("tie_word_embeddings".into(), json!(tie));
    out.insert(
        "rms_norm_eps".into(),
        json!(pos_f32(
            tr.get("rms_norm_eps"),
            Some(1e-6),
            "text.rms_norm_eps"
        )?),
    );
    let (layer_types, layer_strs) =
        parse_layer_types(tr, out["num_hidden_layers"].as_u64().unwrap() as u32)?;
    out.insert("layer_types".into(), Value::Array(layer_strs));

    if layer_types.contains(&LayerMixer::FullAttention) {
        let h = copy_u32(tr, &mut out, "num_attention_heads", "text")?;
        let kv = copy_u32(tr, &mut out, "num_key_value_heads", "text")?;
        let hd = copy_u32(tr, &mut out, "head_dim", "text")?;
        if !h.is_multiple_of(kv) {
            return Err("num_attention_heads must be divisible by num_key_value_heads".into());
        }
        out.insert("rope_parameters".into(), normalize_rope(tr, hd)?);
    }
    if layer_types.contains(&LayerMixer::LinearAttention) {
        check_eq(tr, "mamba_ssm_dtype", json!("float32"), "text")?;
        for k in [
            "linear_num_key_heads",
            "linear_key_head_dim",
            "linear_num_value_heads",
            "linear_value_head_dim",
            "linear_conv_kernel_dim",
        ] {
            copy_u32(tr, &mut out, k, "text")?;
        }
        if !out["linear_num_value_heads"]
            .as_u64()
            .unwrap()
            .is_multiple_of(out["linear_num_key_heads"].as_u64().unwrap())
        {
            return Err("linear_num_value_heads must be divisible by linear_num_key_heads".into());
        }
    }
    if is_moe {
        check_eq(tr, "norm_topk_prob", json!(true), "text")?;
        let ne = copy_u32(tr, &mut out, "num_experts", "text")?;
        let topk = copy_u32(tr, &mut out, "num_experts_per_tok", "text")?;
        copy_u32(tr, &mut out, "moe_intermediate_size", "text")?;
        copy_u32(tr, &mut out, "shared_expert_intermediate_size", "text")?;
        if topk > ne {
            return Err("num_experts_per_tok exceeds num_experts".into());
        }
    } else {
        copy_u32(tr, &mut out, "intermediate_size", "text")?;
    }
    let vision_json = if has_vision_weights {
        let vc = vision_opt.ok_or("visual weights present, but vision_config missing")?;
        Some(normalize_vision(
            vc,
            is_moe,
            out["hidden_size"].as_u64().unwrap() as u32,
        )?)
    } else {
        None
    };
    Ok(DetectedConfig::Qwen3_5(NormalizedQwen35 {
        text_json: out,
        vision_json,
        is_moe,
        layer_types,
    }))
}
