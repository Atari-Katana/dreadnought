//! Configuration parser and validator for Inkling 2 Loop models (`src/models/inkling2/config.h/.cpp`).

use infernix_artifact::schema::{Directory, require_members};
use serde_json::Value;

use crate::config_json::{dim, pos_f32, req_u32};
use crate::error::{ModelError, ModelResult};
use crate::load_options::LoadOptions;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttentionKind {
    Sliding,
    Full,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpertFormat {
    Nvfp4FourOverSix,
    Mxfp8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LoopConfig {
    pub core_start: u32,
    pub core_end: u32,
    pub passes: u32,
    pub message_rank: u32,
}

impl LoopConfig {
    pub const fn core_layers(&self) -> u32 {
        self.core_end - self.core_start
    }
}

#[derive(Debug, Clone)]
pub struct TextConfig {
    pub hidden_size: u32,
    pub vocab_size: u32,
    pub num_hidden_layers: u32,
    pub max_position_embeddings: u32,
    pub heads: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
    pub layer_types: Vec<AttentionKind>,
    pub sliding_window: u32,
    pub relative_dim: u32,
    pub relative_extent: u32,
    pub qk_clip_threshold: f32,
    pub relative_clip_threshold: f32,
    pub log_scaling_alpha: f32,
    pub log_scaling_floor: u32,
    pub conv_kernel: u32,
    pub residual_block: u32,
    pub loop_cfg: LoopConfig,
    pub experts: u32,
    pub top_k: u32,
    pub intermediate: u32,
    pub route_scale: f32,
    pub gate_softcap: f32,
    pub up_softcap: f32,
    pub expert_formats: Vec<ExpertFormat>,
    pub final_logit_softcap: f32,
    pub rms_norm_eps: f32,
    pub eos_token_id: i32,
}

impl TextConfig {
    pub const fn query_width(&self) -> u64 {
        (self.heads as u64) * (self.head_dim as u64)
    }

    pub const fn key_width(&self) -> u64 {
        (self.kv_heads as u64) * (self.head_dim as u64)
    }

    pub const fn visits(&self) -> u32 {
        self.num_hidden_layers + self.loop_cfg.core_layers() * (self.loop_cfg.passes - 1)
    }

    pub const fn visit_layer(&self, visit: u32) -> u32 {
        if visit < self.loop_cfg.core_start {
            return visit;
        }
        let core_visits = self.loop_cfg.core_layers() * self.loop_cfg.passes;
        if visit < self.loop_cfg.core_start + core_visits {
            return self.loop_cfg.core_start
                + (visit - self.loop_cfg.core_start) % self.loop_cfg.core_layers();
        }
        visit - core_visits + self.loop_cfg.core_layers()
    }

    pub const fn visit_pass(&self, visit: u32) -> u32 {
        let core_visits = self.loop_cfg.core_layers() * self.loop_cfg.passes;
        if visit < self.loop_cfg.core_start || visit >= self.loop_cfg.core_start + core_visits {
            0
        } else {
            (visit - self.loop_cfg.core_start) / self.loop_cfg.core_layers()
        }
    }

    pub const fn in_core(&self, layer: u32) -> bool {
        layer >= self.loop_cfg.core_start && layer < self.loop_cfg.core_end
    }

    pub fn layer_passes(&self) -> Vec<u32> {
        let mut out = vec![1u32; self.num_hidden_layers as usize];
        for l in self.loop_cfg.core_start..self.loop_cfg.core_end.min(self.num_hidden_layers) {
            out[l as usize] = self.loop_cfg.passes;
        }
        out
    }
}

#[derive(Debug, Clone)]
pub struct Inkling2Config {
    pub text: TextConfig,
}

/// Parses and validates an `Inkling2LoopForCausalLM` directory config.
pub fn parse_inkling2_config(dir: &Directory, _opts: &LoadOptions) -> ModelResult<Inkling2Config> {
    let comp = dir.component("text")?;
    let val = Value::Object(comp.config.clone());
    require_members(
        &val,
        &[
            "architectures",
            "model_type",
            "hidden_size",
            "num_hidden_layers",
            "vocab_size",
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
            "layer_types",
            "sliding_window",
            "relative_dim",
            "relative_extent",
            "qk_clip_threshold",
            "relative_clip_threshold",
            "log_scaling_alpha",
            "log_scaling_floor",
            "conv_kernel_size",
            "attention_residual_block",
            "loop",
            "num_experts",
            "num_experts_per_tok",
            "moe_intermediate_size",
            "route_scale",
            "gate_softcap",
            "up_softcap",
            "expert_formats",
            "final_logit_softcapping",
            "rms_norm_eps",
            "max_position_embeddings",
            "eos_token_id",
        ],
        &[],
        "Inkling2Loop text config",
    )?;
    if val["architectures"]
        .as_array()
        .and_then(|a| a.first())
        .and_then(Value::as_str)
        != Some("Inkling2LoopForCausalLM")
        || val["model_type"].as_str() != Some("inkling2_loop_text")
    {
        return Err(ModelError::UnsupportedArchitecture(
            "not Inkling2LoopForCausalLM".into(),
        ));
    }

    let hidden_size = dim(&val, "hidden_size")?;
    let num_hidden_layers = dim(&val, "num_hidden_layers")?;
    let heads = dim(&val, "num_attention_heads")?;
    let kv_heads = dim(&val, "num_key_value_heads")?;
    let intermediate = dim(&val, "moe_intermediate_size")?;
    let experts = dim(&val, "num_experts")?;
    let top_k = dim(&val, "num_experts_per_tok")?;
    let residual_block = dim(&val, "attention_residual_block")?;

    let lt_arr = val["layer_types"]
        .as_array()
        .filter(|a| a.len() == num_hidden_layers as usize)
        .ok_or_else(|| {
            ModelError::InvalidConfig("layer_types must match num_hidden_layers".into())
        })?;
    let mut layer_types = Vec::with_capacity(lt_arr.len());
    for l in lt_arr {
        match l.as_str() {
            Some("sliding_attention") => layer_types.push(AttentionKind::Sliding),
            Some("full_attention") => layer_types.push(AttentionKind::Full),
            _ => {
                return Err(ModelError::InvalidConfig(
                    "unknown Inkling2 layer_type".into(),
                ));
            }
        }
    }

    let lv = &val["loop"];
    require_members(
        lv,
        &["core_start", "core_end", "passes", "message_rank"],
        &[],
        "Inkling2 loop",
    )?;
    let loop_cfg = LoopConfig {
        core_start: dim(lv, "core_start")?,
        core_end: dim(lv, "core_end")?,
        passes: dim(lv, "passes")?,
        message_rank: dim(lv, "message_rank")?,
    };

    let fmt_arr = val["expert_formats"]
        .as_array()
        .filter(|a| a.len() == num_hidden_layers as usize)
        .ok_or_else(|| {
            ModelError::InvalidConfig("expert_formats must match num_hidden_layers".into())
        })?;
    let mut expert_formats = Vec::with_capacity(fmt_arr.len());
    for f in fmt_arr {
        match f.as_str() {
            Some("nvfp4_four_over_six") => expert_formats.push(ExpertFormat::Nvfp4FourOverSix),
            Some("mxfp8") => expert_formats.push(ExpertFormat::Mxfp8),
            _ => {
                return Err(ModelError::InvalidConfig(
                    "unsupported Inkling2 expert_format".into(),
                ));
            }
        }
    }

    if !heads.is_multiple_of(kv_heads)
        || !hidden_size.is_multiple_of(32)
        || !intermediate.is_multiple_of(32)
        || top_k > experts
        || loop_cfg.passes < 2
        || loop_cfg.core_start == 0
        || loop_cfg.core_end <= loop_cfg.core_start
        || loop_cfg.core_end >= num_hidden_layers
        || !loop_cfg.core_layers().is_multiple_of(residual_block)
    {
        return Err(ModelError::InvalidConfig(
            "Inkling2 structural invariant failed".into(),
        ));
    }

    Ok(Inkling2Config {
        text: TextConfig {
            hidden_size,
            vocab_size: dim(&val, "vocab_size")?,
            num_hidden_layers,
            max_position_embeddings: dim(&val, "max_position_embeddings")?,
            heads,
            kv_heads,
            head_dim: dim(&val, "head_dim")?,
            layer_types,
            sliding_window: dim(&val, "sliding_window")?,
            relative_dim: dim(&val, "relative_dim")?,
            relative_extent: dim(&val, "relative_extent")?,
            qk_clip_threshold: pos_f32(&val, "qk_clip_threshold")?,
            relative_clip_threshold: pos_f32(&val, "relative_clip_threshold")?,
            log_scaling_alpha: pos_f32(&val, "log_scaling_alpha")?,
            log_scaling_floor: dim(&val, "log_scaling_floor")?,
            conv_kernel: dim(&val, "conv_kernel_size")?,
            residual_block,
            loop_cfg,
            experts,
            top_k,
            intermediate,
            route_scale: pos_f32(&val, "route_scale")?,
            gate_softcap: pos_f32(&val, "gate_softcap")?,
            up_softcap: pos_f32(&val, "up_softcap")?,
            expert_formats,
            final_logit_softcap: pos_f32(&val, "final_logit_softcapping")?,
            rms_norm_eps: pos_f32(&val, "rms_norm_eps")?,
            eos_token_id: req_u32(&val["eos_token_id"], "eos_token_id", false)? as i32,
        },
    })
}
