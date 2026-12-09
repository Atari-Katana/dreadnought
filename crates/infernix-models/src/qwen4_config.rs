//! Configuration parser and validator for Qwen4 models (`src/models/qwen4/config.h/.cpp`).

use infernix_artifact::schema::{Directory, require_id, require_members};
use serde_json::Value;

use crate::config_json::{dim, parse_mrope_sections, pos_f32, req_u32};
use crate::error::{ModelError, ModelResult};
use crate::load_options::LoadOptions;
use crate::qwen4_ngram::{NgramConfig, NgramRowFormat, NgramTableConfig};
use crate::registry::{Architecture, resolve_architecture};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MixerKind {
    Attention,
    Gdn,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GateActivation {
    Sigmoid,
    Silu,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AttentionConfig {
    pub heads: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
}

impl AttentionConfig {
    pub const fn query_width(&self) -> u64 {
        (self.heads as u64) * (self.head_dim as u64)
    }

    pub const fn key_width(&self) -> u64 {
        (self.kv_heads as u64) * (self.head_dim as u64)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct RopeConfig {
    pub theta: f32,
    pub rotary_dim: u32,
    pub mrope_section: [u32; 3],
    pub pair_axes: Vec<u8>,
    pub yarn_factor: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GdnConfig {
    pub key_heads: u32,
    pub key_head_dim: u32,
    pub value_heads: u32,
    pub value_head_dim: u32,
    pub conv_kernel: u32,
    pub output_gate: GateActivation,
    pub output_ggml_tiled: bool,
    pub a_direct: bool,
}

impl GdnConfig {
    pub const fn key_width(&self) -> u64 {
        (self.key_heads as u64) * (self.key_head_dim as u64)
    }

    pub const fn value_width(&self) -> u64 {
        (self.value_heads as u64) * (self.value_head_dim as u64)
    }

    pub const fn conv_channels(&self) -> u64 {
        2 * self.key_width() + self.value_width()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MoeConfig {
    pub experts: u32,
    pub top_k: u32,
    pub intermediate: u32,
    pub shared_intermediate: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HyperConnectionConfig {
    pub streams: u32,
    pub rank: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QsaConfig {
    pub index_heads: u32,
    pub index_head_dim: u32,
    pub budget: u32,
    pub compress_ratio: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PleConfig {
    pub layer: u32,
    pub embed_dim: u32,
    pub conv_kernel: u32,
    pub conv_dilation: u32,
    pub ngram: NgramConfig,
    pub split_parts: u32,
    pub table: Option<NgramTableConfig>,
}

impl PleConfig {
    pub const fn heads(&self) -> u32 {
        (self.ngram.ngram_size - 1) * self.ngram.heads_per_ngram
    }

    pub const fn head_width(&self) -> u32 {
        self.embed_dim / self.heads()
    }

    pub const fn conv_span(&self) -> u32 {
        (self.conv_kernel - 1) * self.conv_dilation
    }
}

#[derive(Debug, Clone)]
pub struct Qwen4Config {
    pub architecture_name: String,
    pub hidden_size: u32,
    pub vocab_size: u32,
    pub num_hidden_layers: u32,
    pub max_position_embeddings: u32,
    pub rms_norm_eps: f32,
    pub eos_token_id: i32,
    pub layer_types: Vec<MixerKind>,
    pub compact_layer_indices: Vec<u32>,
    pub attention_layers: u32,
    pub gdn_layers: u32,
    pub attention: AttentionConfig,
    pub rope: RopeConfig,
    pub gdn: GdnConfig,
    pub moe: MoeConfig,
    pub hc: HyperConnectionConfig,
    pub qsa: QsaConfig,
    pub ple: PleConfig,
}

fn parse_ngram_table(v: &Value) -> ModelResult<NgramTableConfig> {
    require_members(
        v,
        &[
            "format",
            "rows",
            "row_bytes",
            "rows_per_block",
            "block_bytes",
            "header_bytes",
            "blocks",
            "file_bytes",
            "volume_id",
        ],
        &[],
        "n-gram table",
    )?;
    let fmt = match v["format"].as_str() {
        Some("fp8_e4m3fn") => NgramRowFormat::Fp8E4m3,
        Some("iq4_nl") => NgramRowFormat::Iq4Nl,
        Some("q8_0") => NgramRowFormat::Q8_0,
        Some("bf16") => NgramRowFormat::Bf16,
        Some("nvfp4") => NgramRowFormat::Nvfp4,
        _ => {
            return Err(ModelError::InvalidConfig(
                "unsupported ngram_table format".into(),
            ));
        }
    };
    let hex = v["volume_id"]
        .as_str()
        .filter(|s| s.len() == 32)
        .ok_or_else(|| ModelError::InvalidConfig("volume_id must be 32 hex chars".into()))?;
    let mut volume_id = [0u8; 16];
    for (i, slot) in volume_id.iter_mut().enumerate() {
        *slot = u8::from_str_radix(&hex[2 * i..2 * i + 2], 16)
            .map_err(|_| ModelError::InvalidConfig("invalid volume_id hex".into()))?;
    }
    Ok(NgramTableConfig {
        format: fmt,
        rows: v["rows"]
            .as_u64()
            .ok_or_else(|| ModelError::InvalidConfig("rows invalid".into()))?,
        row_bytes: dim(v, "row_bytes")?,
        rows_per_block: dim(v, "rows_per_block")?,
        block_bytes: dim(v, "block_bytes")?,
        header_bytes: dim(v, "header_bytes")?,
        blocks: v["blocks"]
            .as_u64()
            .ok_or_else(|| ModelError::InvalidConfig("blocks invalid".into()))?,
        file_bytes: v["file_bytes"]
            .as_u64()
            .ok_or_else(|| ModelError::InvalidConfig("file_bytes invalid".into()))?,
        volume_id,
    })
}

/// Parses and validates a Qwen4 (`Qwen4ExpForCausalLM` / `Qwen4MoeForCausalLM`) directory config.
pub fn parse_qwen4_config(dir: &Directory, opts: &LoadOptions) -> ModelResult<Qwen4Config> {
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
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
            "rope_parameters",
            "linear_num_key_heads",
            "linear_key_head_dim",
            "linear_num_value_heads",
            "linear_value_head_dim",
            "linear_conv_kernel_dim",
            "output_gate_type",
            "num_experts",
            "num_experts_per_tok",
            "moe_intermediate_size",
            "shared_expert_intermediate_size",
            "norm_topk_prob",
            "hc_count",
            "hc_lowrank",
            "indexer_n_heads",
            "indexer_kv_heads",
            "indexer_head_dim",
            "indexer_budget",
            "indexer_compress_ratio",
            "ple_layer_ids",
            "ple_embed_dim",
            "ple_conv_kernel_size",
            "ngram_size",
            "heads_per_ngram",
            "ngram_vocab_size_base",
            "make_ngram_vocab_size_divisible_by",
            "seed",
            "split_ngram_parts",
            "eos_token_id",
            "ngram_table",
        ],
        &["gdn_output_order", "gdn_a", "expert_a4_activations"],
        "text config",
    )?;
    let archs = val["architectures"]
        .as_array()
        .filter(|a| a.len() == 1)
        .ok_or_else(|| {
            ModelError::InvalidConfig("architectures must name one implementation".into())
        })?;
    let arch_name = require_id(&archs[0], "architecture")?;
    if resolve_architecture(&arch_name, &require_id(&val["model_type"], "model_type")?)?
        != Architecture::Qwen4
    {
        return Err(ModelError::UnsupportedArchitecture(
            "not a Qwen4 architecture".into(),
        ));
    }
    if val["tie_word_embeddings"] != Value::Bool(false)
        || val["norm_topk_prob"] != Value::Bool(true)
    {
        return Err(ModelError::InvalidConfig(
            "Qwen4 requires untied embeddings and norm_topk_prob=true".into(),
        ));
    }
    let vocab_size = dim(&val, "vocab_size")?;
    let num_hidden_layers = dim(&val, "num_hidden_layers")?;
    let eos_u32 = req_u32(&val["eos_token_id"], "eos_token_id", false)?;
    if eos_u32 >= vocab_size {
        return Err(ModelError::InvalidConfig(
            "eos_token_id exceeds vocabulary".into(),
        ));
    }
    let layers_arr = val["layer_types"]
        .as_array()
        .filter(|a| a.len() == num_hidden_layers as usize)
        .ok_or_else(|| ModelError::InvalidConfig("layer_types must cover every layer".into()))?;
    let (mut layer_types, mut compact_layer_indices) = (
        Vec::with_capacity(layers_arr.len()),
        Vec::with_capacity(layers_arr.len()),
    );
    let (mut attn_layers, mut gdn_layers) = (0u32, 0u32);
    for l in layers_arr {
        match l.as_str() {
            Some("full_attention") => {
                layer_types.push(MixerKind::Attention);
                compact_layer_indices.push(attn_layers);
                attn_layers += 1;
            }
            Some("linear_attention") => {
                layer_types.push(MixerKind::Gdn);
                compact_layer_indices.push(gdn_layers);
                gdn_layers += 1;
            }
            _ => return Err(ModelError::InvalidConfig("unknown text layer_type".into())),
        }
    }

    let attention = AttentionConfig {
        heads: dim(&val, "num_attention_heads")?,
        kv_heads: dim(&val, "num_key_value_heads")?,
        head_dim: dim(&val, "head_dim")?,
    };
    if !attention.heads.is_multiple_of(attention.kv_heads) {
        return Err(ModelError::InvalidConfig(
            "attention query heads must divide by KV heads".into(),
        ));
    }
    let mr = parse_mrope_sections(&val["rope_parameters"], attention.head_dim)?;
    let rope = RopeConfig {
        theta: mr.theta,
        rotary_dim: mr.rotary_dim,
        mrope_section: mr.section,
        pair_axes: mr.pair_axes,
        yarn_factor: opts.rope_yarn_factor,
    };

    let output_gate = match val["output_gate_type"].as_str() {
        Some("sigmoid") => GateActivation::Sigmoid,
        Some("silu") => GateActivation::Silu,
        _ => {
            return Err(ModelError::InvalidConfig(
                "output_gate_type must be sigmoid or silu".into(),
            ));
        }
    };
    let output_ggml_tiled =
        val.get("gdn_output_order").and_then(Value::as_str) == Some("ggml_tiled");
    let a_direct = val.get("gdn_a").and_then(Value::as_str) == Some("direct");
    if output_ggml_tiled != a_direct {
        return Err(ModelError::InvalidConfig(
            "gdn_a and gdn_output_order must appear together".into(),
        ));
    }
    let gdn = GdnConfig {
        key_heads: dim(&val, "linear_num_key_heads")?,
        key_head_dim: dim(&val, "linear_key_head_dim")?,
        value_heads: dim(&val, "linear_num_value_heads")?,
        value_head_dim: dim(&val, "linear_value_head_dim")?,
        conv_kernel: dim(&val, "linear_conv_kernel_dim")?,
        output_gate,
        output_ggml_tiled,
        a_direct,
    };
    if !gdn.value_heads.is_multiple_of(gdn.key_heads) {
        return Err(ModelError::InvalidConfig(
            "GDN value heads must divide by key heads".into(),
        ));
    }

    let moe = MoeConfig {
        experts: dim(&val, "num_experts")?,
        top_k: dim(&val, "num_experts_per_tok")?,
        intermediate: dim(&val, "moe_intermediate_size")?,
        shared_intermediate: dim(&val, "shared_expert_intermediate_size")?,
    };
    if moe.top_k > moe.experts {
        return Err(ModelError::InvalidConfig(
            "top_k exceeds num_experts".into(),
        ));
    }
    let hc = HyperConnectionConfig {
        streams: dim(&val, "hc_count")?,
        rank: dim(&val, "hc_lowrank")?,
    };
    if hc.streams < 2 {
        return Err(ModelError::InvalidConfig("hc_count must exceed 1".into()));
    }
    let qsa = QsaConfig {
        index_heads: dim(&val, "indexer_n_heads")?,
        index_head_dim: dim(&val, "indexer_head_dim")?,
        budget: dim(&val, "indexer_budget")?,
        compress_ratio: dim(&val, "indexer_compress_ratio")?,
    };
    if dim(&val, "indexer_kv_heads")? != 1
        || !qsa.budget.is_multiple_of(qsa.compress_ratio)
        || rope.rotary_dim > qsa.index_head_dim
    {
        return Err(ModelError::InvalidConfig(
            "invalid QSA indexer geometry".into(),
        ));
    }

    let ple_arr = val["ple_layer_ids"]
        .as_array()
        .filter(|a| a.len() == 1)
        .ok_or_else(|| ModelError::InvalidConfig("ple_layer_ids must name 1 layer".into()))?;
    let ple_layer_1 = req_u32(&ple_arr[0], "ple_layer_id", true)?;
    if ple_layer_1 > num_hidden_layers || layer_types[(ple_layer_1 - 1) as usize] != MixerKind::Gdn
    {
        return Err(ModelError::InvalidConfig(
            "PLE layer must be a linear-attention layer".into(),
        ));
    }
    let ngram = NgramConfig {
        vocab_size,
        eos_token_id: eos_u32 as i32,
        ngram_size: dim(&val, "ngram_size")?,
        heads_per_ngram: dim(&val, "heads_per_ngram")?,
        ngram_vocab_size_base: val["ngram_vocab_size_base"]
            .as_u64()
            .ok_or_else(|| ModelError::InvalidConfig("ngram_vocab_size_base invalid".into()))?,
        make_ngram_vocab_size_divisible_by: val["make_ngram_vocab_size_divisible_by"]
            .as_u64()
            .ok_or_else(|| ModelError::InvalidConfig("divisible_by invalid".into()))?,
        seed: val["seed"]
            .as_u64()
            .ok_or_else(|| ModelError::InvalidConfig("seed invalid".into()))?,
    };
    let table = if val["ngram_table"].is_null() {
        None
    } else {
        Some(parse_ngram_table(&val["ngram_table"])?)
    };
    let ple = PleConfig {
        layer: ple_layer_1 - 1,
        embed_dim: dim(&val, "ple_embed_dim")?,
        conv_kernel: dim(&val, "ple_conv_kernel_size")?,
        conv_dilation: ngram.ngram_size,
        ngram,
        split_parts: dim(&val, "split_ngram_parts")?,
        table,
    };

    Ok(Qwen4Config {
        architecture_name: arch_name,
        hidden_size: dim(&val, "hidden_size")?,
        vocab_size,
        num_hidden_layers,
        max_position_embeddings: dim(&val, "max_position_embeddings")?,
        rms_norm_eps: pos_f32(&val, "rms_norm_eps")?,
        eos_token_id: eos_u32 as i32,
        layer_types,
        compact_layer_indices,
        attention_layers: attn_layers,
        gdn_layers,
        attention,
        rope,
        gdn,
        moe,
        hc,
        qsa,
        ple,
    })
}
