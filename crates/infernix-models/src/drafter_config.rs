//! Configuration types and JSON parsers for MTP, DFlash2, DSpark, and DSpine drafters.

use infernix_artifact::schema::Directory;
use serde_json::Value;

use crate::config_json::{dim, pos_f32, req_u32};
use crate::error::{ModelError, ModelResult};
use crate::inkling2_config::Inkling2Config;
use crate::load_options::SpeculativeBackend;
use crate::qwen3_5_config::{AttentionConfig, FfnConfig, Qwen3_5Config};
use crate::qwen4_config::Qwen4Config;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DrafterKind {
    Mtp,
    DFlash2,
    DSpark,
    DSpine,
}

#[derive(Debug, Clone, Default)]
pub struct DrafterTargetMeta {
    pub hidden_size: u32,
    pub vocab_size: u32,
    pub num_target_layers: u32,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub rotary_dim: u32,
    pub mrope_section: [u32; 3],
    pub attention: Option<AttentionConfig>,
    pub ffn: Option<FfnConfig>,
    pub final_logit_softcap: f32,
    pub is_qwen4: bool,
}

impl DrafterTargetMeta {
    pub fn from_qwen3_5(c: &Qwen3_5Config) -> Self {
        let t = &c.text;
        let rp = t.rope_parameters.as_ref();
        Self {
            hidden_size: t.hidden_size,
            vocab_size: t.vocab_size,
            num_target_layers: t.num_hidden_layers,
            rms_norm_eps: t.rms_norm_eps,
            rope_theta: rp.map_or(10_000.0, |r| r.rope_theta),
            rotary_dim: rp.map_or(0, |r| r.rotary_dim),
            mrope_section: rp.map_or([0; 3], |r| r.mrope_section),
            attention: t.attention,
            ffn: Some(t.ffn),
            final_logit_softcap: 0.0,
            is_qwen4: false,
        }
    }

    pub fn from_inkling2(c: &Inkling2Config) -> Self {
        let t = &c.text;
        Self {
            hidden_size: t.hidden_size,
            vocab_size: t.vocab_size,
            num_target_layers: t.visits(),
            rms_norm_eps: t.rms_norm_eps,
            rope_theta: 10_000.0,
            rotary_dim: t.head_dim,
            mrope_section: [t.head_dim / 2, 0, 0],
            attention: None,
            ffn: None,
            final_logit_softcap: t.final_logit_softcap,
            is_qwen4: false,
        }
    }

    pub fn from_qwen4(c: &Qwen4Config) -> Self {
        Self {
            hidden_size: c.hidden_size,
            vocab_size: c.vocab_size,
            num_target_layers: c.num_hidden_layers,
            rms_norm_eps: c.rms_norm_eps,
            rope_theta: c.rope.theta,
            rotary_dim: c.rope.rotary_dim,
            mrope_section: c.rope.mrope_section,
            attention: None,
            ffn: None,
            final_logit_softcap: 0.0,
            is_qwen4: true,
        }
    }
}

#[derive(Debug, Clone)]
pub struct DraftBackboneConfig {
    pub attention: AttentionConfig,
    pub intermediate_size: u32,
    pub num_hidden_layers: u32,
    pub layer_sliding: Vec<bool>,
    pub sliding_window: u32,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub target_layer_ids: Vec<u32>,
    pub mask_token_id: u32,
    pub block_size: u32,
    pub conv_kernel_size: u32,
    pub conv_group_size: u32,
    pub selector_rank: u32,
    pub selector_top_k: u32,
    pub softcap: f32,
    pub softcap_after_correction: bool,
    pub causal: bool,
    pub markov_rank: u32,
    pub code_size: u32,
    pub bridge_rank: u32,
    pub bridge_eps: f32,
}

pub fn resolve_drafter_kind(
    dir: &Directory,
    backend: SpeculativeBackend,
) -> ModelResult<DrafterKind> {
    match backend {
        SpeculativeBackend::Mtp => Ok(DrafterKind::Mtp),
        SpeculativeBackend::DFlash => Err(ModelError::UnsupportedArchitecture(
            "vanilla DFlash drafter is not supported; use DFlash2".into(),
        )),
        SpeculativeBackend::DFlash2 => Ok(DrafterKind::DFlash2),
        SpeculativeBackend::DSpark => Ok(DrafterKind::DSpark),
        SpeculativeBackend::DSpine => Ok(DrafterKind::DSpine),
        SpeculativeBackend::None => [
            ("dflash2", DrafterKind::DFlash2),
            ("dspine", DrafterKind::DSpine),
            ("dspark", DrafterKind::DSpark),
            ("mtp", DrafterKind::Mtp),
        ]
        .into_iter()
        .find(|(c, _)| dir.components.contains_key(*c))
        .map(|(_, k)| k)
        .ok_or_else(|| ModelError::InvalidConfig("draft_model has no recognized drafter".into())),
    }
}

fn inv(msg: &str) -> ModelError {
    ModelError::InvalidConfig(msg.into())
}

pub fn parse_block_config(
    kind: DrafterKind,
    dir: &Directory,
    m: &DrafterTargetMeta,
) -> ModelResult<DraftBackboneConfig> {
    let comp = match kind {
        DrafterKind::DFlash2 => "dflash2",
        DrafterKind::DSpark => "dspark",
        DrafterKind::DSpine => "dspine",
        DrafterKind::Mtp => unreachable!(),
    };
    let val = Value::Object(dir.component(comp)?.config.clone());
    let nl = dim(&val, "num_hidden_layers")?;
    let sub = match kind {
        DrafterKind::DFlash2 => &val["dflash_config"],
        DrafterKind::DSpark => &val,
        DrafterKind::DSpine => &val["dspine_config"],
        DrafterKind::Mtp => unreachable!(),
    };
    let mask_id = if kind == DrafterKind::DSpark {
        0
    } else {
        req_u32(&sub["mask_token_id"], "mask_token_id", false)?
    };
    if mask_id >= m.vocab_size {
        return Err(inv("mask_token_id >= vocab_size"));
    }
    if kind != DrafterKind::DFlash2 && dim(&val, "hidden_size")? != m.hidden_size {
        return Err(inv("drafter hidden_size mismatch"));
    }
    let max_tap = if kind == DrafterKind::DSpine {
        m.num_target_layers - 1
    } else {
        m.num_target_layers
    };
    let taps = sub["target_layer_ids"]
        .as_array()
        .filter(|a| !a.is_empty())
        .ok_or_else(|| inv("empty target_layer_ids"))?;
    let mut target_layer_ids = Vec::with_capacity(taps.len());
    for it in taps {
        let id = req_u32(it, "target_layer_ids", false)?;
        if id > max_tap {
            return Err(inv("target_layer_id out of range"));
        }
        target_layer_ids.push(id);
    }

    let lt = val["layer_types"]
        .as_array()
        .filter(|a| a.len() == nl as usize);
    let layer_sliding = lt.map_or_else(
        || vec![true; nl as usize],
        |a| {
            a.iter()
                .map(|x| x.as_str() != Some("full_attention"))
                .collect()
        },
    );
    let rp = if val["rope_parameters"].is_object() {
        &val["rope_parameters"]
    } else {
        &val
    };
    let def_win = if kind == DrafterKind::DSpark {
        1024
    } else {
        2048
    };
    let mut cfg = DraftBackboneConfig {
        attention: AttentionConfig {
            num_attention_heads: dim(&val, "num_attention_heads")?,
            num_key_value_heads: dim(&val, "num_key_value_heads")?,
            head_dim: dim(&val, "head_dim")?,
        },
        intermediate_size: dim(&val, "intermediate_size")?,
        num_hidden_layers: nl,
        layer_sliding,
        sliding_window: val["sliding_window"]
            .as_u64()
            .or_else(|| val["max_position_embeddings"].as_u64())
            .unwrap_or(def_win) as u32,
        rms_norm_eps: pos_f32(&val, "rms_norm_eps")?,
        rope_theta: pos_f32(rp, "rope_theta")?,
        target_layer_ids,
        mask_token_id: mask_id,
        block_size: sub["block_size"]
            .as_u64()
            .or_else(|| val["block_size"].as_u64())
            .unwrap_or(8)
            .max(2) as u32,
        conv_kernel_size: 2,
        conv_group_size: 16,
        selector_rank: 0,
        selector_top_k: 16,
        softcap: if kind == DrafterKind::DSpark {
            m.final_logit_softcap
        } else {
            sub["final_logit_softcapping"].as_f64().unwrap_or(0.0) as f32
        },
        softcap_after_correction: sub["selector_softcap_mode"].as_str() == Some("after_correction"),
        causal: kind == DrafterKind::DSpine || val["causal"].as_bool().unwrap_or(false),
        markov_rank: 0,
        code_size: 0,
        bridge_rank: 0,
        bridge_eps: 1e-6,
    };
    match kind {
        DrafterKind::DFlash2 => {
            cfg.conv_kernel_size = dim(sub, "conv_kernel_size")?;
            cfg.conv_group_size = dim(sub, "conv_group_size")?;
            if !m.hidden_size.is_multiple_of(cfg.conv_group_size) {
                return Err(inv("conv_group_size must divide hidden_size"));
            }
            cfg.selector_rank = dim(sub, "selector_rank")?;
            cfg.selector_top_k = dim(sub, "selector_top_k")?;
            if cfg.selector_top_k == 0 {
                return Err(inv("selector_top_k must be > 0"));
            }
        }
        DrafterKind::DSpark => {
            if cfg.target_layer_ids.len() > 32 {
                return Err(inv("dspark supports at most 32 target_layer_ids"));
            }
            cfg.markov_rank = dim(&val, "markov_rank")?;
        }
        DrafterKind::DSpine => {
            cfg.selector_top_k = dim(sub, "head_top_k")?;
            if cfg.selector_top_k == 0 {
                return Err(inv("head_top_k must be > 0"));
            }
            cfg.code_size = dim(sub, "code_size")?;
            cfg.bridge_rank = dim(sub, "rank")?;
            cfg.bridge_eps = pos_f32(sub, "bridge_eps")?;
        }
        DrafterKind::Mtp => unreachable!(),
    }
    let hd = cfg.attention.head_dim;
    if hd == 0 || hd > 256 || !hd.is_multiple_of(8) {
        return Err(inv(
            "drafter head_dim must be in 8..=256 and divisible by 8",
        ));
    }
    if cfg.attention.num_key_value_heads == 0
        || !cfg
            .attention
            .num_attention_heads
            .is_multiple_of(cfg.attention.num_key_value_heads)
    {
        return Err(inv(
            "drafter num_attention_heads must be divisible by kv heads",
        ));
    }
    Ok(cfg)
}
