//! Configuration parser and validators for Qwen3.5 Dense & MoE models
//! (`src/models/qwen3_5/config.h/.cpp`).

use infernix_artifact::schema::{Directory, require_id, require_members};
use serde_json::Value;

use crate::config_json::{dim, parse_mrope_sections, pos_f32};
use crate::error::{ModelError, ModelResult};
use crate::load_options::LoadOptions;
use crate::registry::{Architecture, resolve_architecture};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MixerKind {
    FullAttention,
    LinearAttention,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AttentionConfig {
    pub num_attention_heads: u32,
    pub num_key_value_heads: u32,
    pub head_dim: u32,
}

impl AttentionConfig {
    pub const fn query_width(&self) -> u64 {
        (self.num_attention_heads as u64) * (self.head_dim as u64)
    }

    pub const fn key_width(&self) -> u64 {
        (self.num_key_value_heads as u64) * (self.head_dim as u64)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct RopeConfig {
    pub rope_theta: f32,
    pub partial_rotary_factor: f32,
    pub mrope_section: [u32; 3],
    pub rotary_dim: u32,
    pub pair_axes: Vec<u8>,
    pub yarn_factor: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GdnConfig {
    pub linear_num_key_heads: u32,
    pub linear_key_head_dim: u32,
    pub linear_num_value_heads: u32,
    pub linear_value_head_dim: u32,
    pub linear_conv_kernel_dim: u32,
}

impl GdnConfig {
    pub const fn key_width(&self) -> u64 {
        (self.linear_num_key_heads as u64) * (self.linear_key_head_dim as u64)
    }

    pub const fn value_width(&self) -> u64 {
        (self.linear_num_value_heads as u64) * (self.linear_value_head_dim as u64)
    }

    pub const fn conv_channels(&self) -> u64 {
        2 * self.key_width() + self.value_width()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DenseConfig {
    pub intermediate_size: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MoeConfig {
    pub num_experts: u32,
    pub num_experts_per_tok: u32,
    pub moe_intermediate_size: u32,
    pub shared_expert_intermediate_size: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FfnConfig {
    Dense(DenseConfig),
    Moe(MoeConfig),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LoopVariant {
    pub layer: u32,
    pub pass: u32,
    pub depth: u32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct LoopConfig {
    pub stored_layers: u32,
    pub core_begin: u32,
    pub core_end: u32,
    pub coda_end: u32,
    pub gate_slots: u32,
    pub trained_passes: u32,
    pub passes: u32,
}

impl LoopConfig {
    pub const fn core_layers(&self) -> u32 {
        self.core_end - self.core_begin
    }

    fn slot(&self, index: u32) -> u32 {
        index.min((self.gate_slots - 1).min(self.trained_passes - 2))
    }

    pub fn pass_slot(&self, pass: u32) -> u32 {
        self.slot(pass - 1)
    }

    pub fn remaining_slot(&self, pass: u32, depth: u32) -> u32 {
        self.slot(depth - 1 - pass)
    }

    pub const fn visit_of(&self, layer: u32) -> u32 {
        if layer < self.core_begin {
            layer
        } else {
            layer + (self.passes - 1) * self.core_layers()
        }
    }

    pub const fn visit_at(&self, layer: u32, pass: u32) -> u32 {
        if layer < self.core_begin {
            layer
        } else if layer < self.core_end {
            layer + pass * self.core_layers()
        } else {
            layer + (self.passes - 1) * self.core_layers()
        }
    }

    pub fn variants(&self) -> Vec<LoopVariant> {
        let mut out = Vec::new();
        for depth in 1..self.passes {
            for pass in 1..depth {
                for layer in self.core_begin..self.core_end {
                    out.push(LoopVariant { layer, pass, depth });
                }
            }
            if depth == 1 {
                for layer in self.core_end..self.coda_end {
                    out.push(LoopVariant {
                        layer,
                        pass: 0,
                        depth: 1,
                    });
                }
            }
        }
        out
    }
}

#[derive(Debug, Clone)]
pub struct TextConfig {
    pub architecture: Architecture,
    pub hidden_size: u32,
    pub vocab_size: u32,
    pub num_hidden_layers: u32,
    pub max_position_embeddings: u32,
    pub tie_word_embeddings: bool,
    pub rms_norm_eps: f32,
    pub layer_types: Vec<MixerKind>,
    pub compact_layer_indices: Vec<u32>,
    pub full_attention_layers: u32,
    pub linear_attention_layers: u32,
    pub attention: Option<AttentionConfig>,
    pub rope_parameters: Option<RopeConfig>,
    pub gdn: Option<GdnConfig>,
    pub ffn: FfnConfig,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VisionConfig {
    pub depth: u32,
    pub hidden_size: u32,
    pub intermediate_size: u32,
    pub num_heads: u32,
    pub patch_size: u32,
    pub temporal_patch_size: u32,
    pub spatial_merge_size: u32,
    pub num_position_embeddings: u32,
    pub position_grid_side: u32,
}

#[derive(Debug, Clone)]
pub struct Qwen3_5Config {
    pub text: TextConfig,
    pub vision: Option<VisionConfig>,
}

/// Parses and validates a Qwen3.5 (`Qwen3_5ForCausalLM` / `Qwen3_5MoeForCausalLM`) directory config.
pub fn parse_qwen3_5_config(dir: &Directory, opts: &LoadOptions) -> ModelResult<Qwen3_5Config> {
    let comp = dir.component("text")?;
    let val = Value::Object(comp.config.clone());
    require_members(
        &val,
        &[
            "architectures",
            "model_type",
            "hidden_size",
            "vocab_size",
            "num_hidden_layers",
            "max_position_embeddings",
            "tie_word_embeddings",
            "rms_norm_eps",
            "layer_types",
        ],
        &[
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
            "rope_parameters",
            "linear_num_key_heads",
            "linear_key_head_dim",
            "linear_num_value_heads",
            "linear_value_head_dim",
            "linear_conv_kernel_dim",
            "intermediate_size",
            "num_experts",
            "num_experts_per_tok",
            "moe_intermediate_size",
            "shared_expert_intermediate_size",
        ],
        "text config",
    )?;
    let archs = val["architectures"]
        .as_array()
        .filter(|a| a.len() == 1)
        .ok_or_else(|| {
            ModelError::InvalidConfig("architectures must name one implementation".into())
        })?;
    let arch = resolve_architecture(
        &require_id(&archs[0], "architecture")?,
        &require_id(&val["model_type"], "model_type")?,
    )?;
    if !matches!(arch, Architecture::Qwen3_5 | Architecture::Qwen3_5Moe) {
        return Err(ModelError::UnsupportedArchitecture(
            "not a Qwen3.5 architecture".into(),
        ));
    }
    let tie = val["tie_word_embeddings"]
        .as_bool()
        .ok_or_else(|| ModelError::InvalidConfig("tie_word_embeddings must be boolean".into()))?;
    let num_hidden_layers = dim(&val, "num_hidden_layers")?;
    let layers_arr = val["layer_types"]
        .as_array()
        .filter(|a| a.len() == num_hidden_layers as usize)
        .ok_or_else(|| {
            ModelError::InvalidConfig("layer_types must cover every text block".into())
        })?;

    let (mut layer_types, mut compact_layer_indices) = (
        Vec::with_capacity(layers_arr.len()),
        Vec::with_capacity(layers_arr.len()),
    );
    let (mut full_cnt, mut lin_cnt) = (0u32, 0u32);
    for l in layers_arr {
        match l.as_str() {
            Some("full_attention") => {
                layer_types.push(MixerKind::FullAttention);
                compact_layer_indices.push(full_cnt);
                full_cnt += 1;
            }
            Some("linear_attention") => {
                layer_types.push(MixerKind::LinearAttention);
                compact_layer_indices.push(lin_cnt);
                lin_cnt += 1;
            }
            _ => return Err(ModelError::InvalidConfig("unknown text layer_type".into())),
        }
    }

    let attention = if full_cnt > 0 || comp.config.contains_key("head_dim") {
        let a = AttentionConfig {
            num_attention_heads: dim(&val, "num_attention_heads")?,
            num_key_value_heads: dim(&val, "num_key_value_heads")?,
            head_dim: dim(&val, "head_dim")?,
        };
        if !a.num_attention_heads.is_multiple_of(a.num_key_value_heads) {
            return Err(ModelError::InvalidConfig(
                "attention query heads must be divisible by KV heads".into(),
            ));
        }
        Some(a)
    } else {
        None
    };

    let rope_parameters = attention
        .as_ref()
        .map(|a| {
            let mr = parse_mrope_sections(&val["rope_parameters"], a.head_dim)?;
            Ok::<_, ModelError>(RopeConfig {
                rope_theta: mr.theta,
                partial_rotary_factor: mr.partial,
                mrope_section: mr.section,
                rotary_dim: mr.rotary_dim,
                pair_axes: mr.pair_axes,
                yarn_factor: opts.rope_yarn_factor,
            })
        })
        .transpose()?;

    let gdn = if lin_cnt > 0 || comp.config.contains_key("linear_num_key_heads") {
        let g = GdnConfig {
            linear_num_key_heads: dim(&val, "linear_num_key_heads")?,
            linear_key_head_dim: dim(&val, "linear_key_head_dim")?,
            linear_num_value_heads: dim(&val, "linear_num_value_heads")?,
            linear_value_head_dim: dim(&val, "linear_value_head_dim")?,
            linear_conv_kernel_dim: dim(&val, "linear_conv_kernel_dim")?,
        };
        if !g
            .linear_num_value_heads
            .is_multiple_of(g.linear_num_key_heads)
        {
            return Err(ModelError::InvalidConfig(
                "GDN value heads must be divisible by key heads".into(),
            ));
        }
        Some(g)
    } else {
        None
    };

    let ffn = parse_ffn(&val, arch, comp)?;
    let vision = if opts.vision && dir.components.contains_key("vision") {
        Some(parse_vision(dir)?)
    } else {
        None
    };

    Ok(Qwen3_5Config {
        text: TextConfig {
            architecture: arch,
            hidden_size: dim(&val, "hidden_size")?,
            vocab_size: dim(&val, "vocab_size")?,
            num_hidden_layers,
            max_position_embeddings: dim(&val, "max_position_embeddings")?,
            tie_word_embeddings: tie,
            rms_norm_eps: pos_f32(&val, "rms_norm_eps")?,
            layer_types,
            compact_layer_indices,
            full_attention_layers: full_cnt,
            linear_attention_layers: lin_cnt,
            attention,
            rope_parameters,
            gdn,
            ffn,
        },
        vision,
    })
}

fn parse_ffn(
    val: &Value,
    arch: Architecture,
    comp: &infernix_artifact::schema::Component,
) -> ModelResult<FfnConfig> {
    if arch == Architecture::Qwen3_5Moe {
        if comp.config.contains_key("intermediate_size") {
            return Err(ModelError::InvalidConfig(
                "MoE config carries Dense FFN width".into(),
            ));
        }
        let moe = MoeConfig {
            num_experts: dim(val, "num_experts")?,
            num_experts_per_tok: dim(val, "num_experts_per_tok")?,
            moe_intermediate_size: dim(val, "moe_intermediate_size")?,
            shared_expert_intermediate_size: dim(val, "shared_expert_intermediate_size")?,
        };
        if moe.num_experts_per_tok > moe.num_experts {
            return Err(ModelError::InvalidConfig(
                "selected experts exceed expert count".into(),
            ));
        }
        Ok(FfnConfig::Moe(moe))
    } else {
        for key in [
            "num_experts",
            "num_experts_per_tok",
            "moe_intermediate_size",
            "shared_expert_intermediate_size",
        ] {
            if comp.config.contains_key(key) {
                return Err(ModelError::InvalidConfig(
                    "Dense config carries MoE fields".into(),
                ));
            }
        }
        Ok(FfnConfig::Dense(DenseConfig {
            intermediate_size: dim(val, "intermediate_size")?,
        }))
    }
}

fn parse_vision(dir: &Directory) -> ModelResult<VisionConfig> {
    let vc = Value::Object(dir.component("vision")?.config.clone());
    require_members(
        &vc,
        &[
            "model_type",
            "depth",
            "hidden_size",
            "intermediate_size",
            "num_heads",
            "patch_size",
            "temporal_patch_size",
            "spatial_merge_size",
            "num_position_embeddings",
        ],
        &[],
        "vision config",
    )?;
    let npos = dim(&vc, "num_position_embeddings")?;
    let side = (f64::from(npos)).sqrt() as u32;
    if side * side != npos {
        return Err(ModelError::InvalidConfig(
            "Vision num_position_embeddings must be a perfect square".into(),
        ));
    }
    Ok(VisionConfig {
        depth: dim(&vc, "depth")?,
        hidden_size: dim(&vc, "hidden_size")?,
        intermediate_size: dim(&vc, "intermediate_size")?,
        num_heads: dim(&vc, "num_heads")?,
        patch_size: dim(&vc, "patch_size")?,
        temporal_patch_size: dim(&vc, "temporal_patch_size")?,
        spatial_merge_size: dim(&vc, "spatial_merge_size")?,
        num_position_embeddings: npos,
        position_grid_side: side,
    })
}
