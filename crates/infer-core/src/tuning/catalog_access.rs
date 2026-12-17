//! Dynamic get/set accessors by dotted key for `TuningConfig`.

#[path = "catalog_access_ext.rs"]
mod ext;

use super::{TuningConfig, TuningValue};
use crate::error::{CoreError, CoreResult};

pub(crate) fn as_bool(v: TuningValue, k: &str) -> CoreResult<bool> {
    match v {
        TuningValue::Bool(b) => Ok(b),
        _ => Err(CoreError::InvalidArgument(format!("{k} expects bool"))),
    }
}

pub(crate) fn as_u32(v: TuningValue, k: &str) -> CoreResult<u32> {
    match v {
        TuningValue::Uint(u) => u32::try_from(u).map_err(|_| CoreError::Overflow("u32")),
        TuningValue::Int(i) if i >= 0 => u32::try_from(i).map_err(|_| CoreError::Overflow("u32")),
        _ => Err(CoreError::InvalidArgument(format!("{k} expects uint"))),
    }
}

pub(crate) fn as_u16(v: TuningValue, k: &str) -> CoreResult<u16> {
    match v {
        TuningValue::Uint(u) => u16::try_from(u).map_err(|_| CoreError::Overflow("u16")),
        TuningValue::Int(i) if i >= 0 => u16::try_from(i).map_err(|_| CoreError::Overflow("u16")),
        _ => Err(CoreError::InvalidArgument(format!("{k} expects u16"))),
    }
}

pub(crate) fn as_u64(v: TuningValue, k: &str) -> CoreResult<u64> {
    match v {
        TuningValue::Uint(u) => Ok(u),
        TuningValue::Int(i) if i >= 0 => Ok(i as u64),
        _ => Err(CoreError::InvalidArgument(format!("{k} expects u64"))),
    }
}

pub(crate) fn as_usize(v: TuningValue, k: &str) -> CoreResult<usize> {
    usize::try_from(as_u64(v, k)?).map_err(|_| CoreError::Overflow("usize"))
}

pub(crate) fn as_i32(v: TuningValue, k: &str) -> CoreResult<i32> {
    match v {
        TuningValue::Int(i) => i32::try_from(i).map_err(|_| CoreError::Overflow("i32")),
        TuningValue::Uint(u) => i32::try_from(u).map_err(|_| CoreError::Overflow("i32")),
        _ => Err(CoreError::InvalidArgument(format!("{k} expects i32"))),
    }
}

pub(crate) fn as_i64(v: TuningValue, k: &str) -> CoreResult<i64> {
    match v {
        TuningValue::Int(i) => Ok(i),
        TuningValue::Uint(u) => i64::try_from(u).map_err(|_| CoreError::Overflow("i64")),
        _ => Err(CoreError::InvalidArgument(format!("{k} expects i64"))),
    }
}

pub(crate) fn as_f64(v: TuningValue, k: &str) -> CoreResult<f64> {
    let f = match v {
        TuningValue::Float(f) => f,
        TuningValue::Uint(u) => u as f64,
        TuningValue::Int(i) => i as f64,
        _ => return Err(CoreError::InvalidArgument(format!("{k} expects float"))),
    };
    if !f.is_finite() {
        return Err(CoreError::InvalidArgument(format!(
            "{k} must be finite (got {f})"
        )));
    }
    Ok(f)
}

pub(crate) fn as_f32(v: TuningValue, k: &str) -> CoreResult<f32> {
    let f = as_f64(v, k)? as f32;
    if !f.is_finite() {
        return Err(CoreError::InvalidArgument(format!(
            "{k} must fit finite f32"
        )));
    }
    Ok(f)
}

pub(crate) fn as_string(v: TuningValue, k: &str) -> CoreResult<String> {
    match v {
        TuningValue::String(s) => Ok(s),
        _ => Err(CoreError::InvalidArgument(format!("{k} expects string"))),
    }
}

pub(crate) fn as_string_list(v: TuningValue, k: &str) -> CoreResult<Vec<String>> {
    match v {
        TuningValue::StringList(xs) => Ok(xs),
        _ => Err(CoreError::InvalidArgument(format!(
            "{k} expects string list"
        ))),
    }
}

/// Reads a tunable value by dotted key.
pub fn get_value(cfg: &TuningConfig, key: &str) -> CoreResult<TuningValue> {
    let val = match key {
        "core.nvrtc_opt_level" => TuningValue::Uint(u64::from(cfg.core.nvrtc_opt_level)),
        "core.nvrtc_max_registers" => TuningValue::Uint(u64::from(cfg.core.nvrtc_max_registers)),
        "core.nvrtc_dopt" => TuningValue::Bool(cfg.core.nvrtc_dopt),
        "core.nvrtc_extra_vectorization" => TuningValue::Bool(cfg.core.nvrtc_extra_vectorization),
        "core.nvrtc_fmad" => TuningValue::Bool(cfg.core.nvrtc_fmad),
        "core.nvrtc_ftz" => TuningValue::Bool(cfg.core.nvrtc_ftz),
        "core.vmm_use_recommended_granularity" => {
            TuningValue::Bool(cfg.core.vmm_use_recommended_granularity)
        }
        "core.vmm_chunk_granularity_mult" => {
            TuningValue::Uint(cfg.core.vmm_chunk_granularity_mult as u64)
        }
        "core.past_budget_margin_bytes" => TuningValue::Uint(cfg.core.past_budget_margin_bytes),
        "core.spill_tolerance_bytes" => TuningValue::Uint(cfg.core.spill_tolerance_bytes),
        "core.direct_io_alignment" => TuningValue::Uint(cfg.core.direct_io_alignment as u64),
        "core.direct_io_max_win_chunk" => {
            TuningValue::Uint(cfg.core.direct_io_max_win_chunk as u64)
        }
        "ops.tiled_min_m" => TuningValue::Uint(cfg.ops.tiled_min_m as u64),
        "ops.gemv_vec4_max_m" => TuningValue::Uint(cfg.ops.gemv_vec4_max_m as u64),
        "ops.bf16_tc_bm" => TuningValue::Uint(u64::from(cfg.ops.bf16_tc_bm)),
        "ops.bf16_tc_bn" => TuningValue::Uint(u64::from(cfg.ops.bf16_tc_bn)),
        "ops.bf16_tc_bk" => TuningValue::Uint(u64::from(cfg.ops.bf16_tc_bk)),
        "ops.bf16_tc_warps_m" => TuningValue::Uint(u64::from(cfg.ops.bf16_tc_warps_m)),
        "ops.bf16_tc_warps_n" => TuningValue::Uint(u64::from(cfg.ops.bf16_tc_warps_n)),
        "ops.quant_tc_bm" => TuningValue::Uint(u64::from(cfg.ops.quant_tc_bm)),
        "ops.quant_tc_bn" => TuningValue::Uint(u64::from(cfg.ops.quant_tc_bn)),
        "ops.quant_tc_bk" => TuningValue::Uint(u64::from(cfg.ops.quant_tc_bk)),
        "ops.quant_tc_warps_m" => TuningValue::Uint(u64::from(cfg.ops.quant_tc_warps_m)),
        "ops.quant_tc_warps_n" => TuningValue::Uint(u64::from(cfg.ops.quant_tc_warps_n)),
        "ops.linear_block_threads" => TuningValue::Uint(u64::from(cfg.ops.linear_block_threads)),
        "ops.linear_vec4_threads" => TuningValue::Uint(u64::from(cfg.ops.linear_vec4_threads)),
        "ops.linear_fused_warp_threads" => {
            TuningValue::Uint(u64::from(cfg.ops.linear_fused_warp_threads))
        }
        "ops.adapters_block_threads" => {
            TuningValue::Uint(u64::from(cfg.ops.adapters_block_threads))
        }
        "ops.attention_block_threads" => {
            TuningValue::Uint(u64::from(cfg.ops.attention_block_threads))
        }
        "ops.elementwise_block_threads" => {
            TuningValue::Uint(u64::from(cfg.ops.elementwise_block_threads))
        }
        "ops.ggml_block_threads" => TuningValue::Uint(u64::from(cfg.ops.ggml_block_threads)),
        "ops.kv_quant_block_threads" => {
            TuningValue::Uint(u64::from(cfg.ops.kv_quant_block_threads))
        }
        "ops.linear_attn_block_threads" => {
            TuningValue::Uint(u64::from(cfg.ops.linear_attn_block_threads))
        }
        "ops.gdn_block_min" => TuningValue::Uint(u64::from(cfg.ops.gdn_block_min)),
        "ops.gdn_block_max" => TuningValue::Uint(u64::from(cfg.ops.gdn_block_max)),
        "ops.lossless_block_threads" => {
            TuningValue::Uint(u64::from(cfg.ops.lossless_block_threads))
        }
        "ops.mixer_block_threads" => TuningValue::Uint(u64::from(cfg.ops.mixer_block_threads)),
        "ops.mixer_scratch_alignment" => TuningValue::Uint(cfg.ops.mixer_scratch_alignment as u64),
        "ops.moe_block_threads" => TuningValue::Uint(u64::from(cfg.ops.moe_block_threads)),
        "ops.argmax_block_threads" => TuningValue::Uint(u64::from(cfg.ops.argmax_block_threads)),
        "ops.sample_block_threads" => TuningValue::Uint(u64::from(cfg.ops.sample_block_threads)),
        "ops.sample_topk_iters" => TuningValue::Uint(u64::from(cfg.ops.sample_topk_iters)),
        "ops.sample_topp_iters" => TuningValue::Uint(u64::from(cfg.ops.sample_topp_iters)),
        "ops.norm_rope_block_threads" => {
            TuningValue::Uint(u64::from(cfg.ops.norm_rope_block_threads))
        }
        "ops.stream_mix_block_threads" => {
            TuningValue::Uint(u64::from(cfg.ops.stream_mix_block_threads))
        }
        "artifact.default_max_file_bytes" => TuningValue::Uint(cfg.artifact.default_max_file_bytes),
        "artifact.reader_max_dir_bytes" => TuningValue::Uint(cfg.artifact.reader_max_dir_bytes),
        "artifact.safetensors_max_header_bytes" => {
            TuningValue::Uint(cfg.artifact.safetensors_max_header_bytes)
        }
        "artifact.ablate_alpha_max" => TuningValue::Float(cfg.artifact.ablate_alpha_max),
        "artifact.ablate_min_norm" => TuningValue::Float(cfg.artifact.ablate_min_norm),
        "artifact.ablate_gate_unit_tolerance" => {
            TuningValue::Float(cfg.artifact.ablate_gate_unit_tolerance)
        }
        "text.max_token_id" => TuningValue::Int(cfg.text.max_token_id),
        "text.bpe_min_capacity" => TuningValue::Uint(cfg.text.bpe_min_capacity as u64),
        "text.bpe_load_factor_divisor" => {
            TuningValue::Uint(cfg.text.bpe_load_factor_divisor as u64)
        }
        "text.json_schema_opt_prop_cutoff" => {
            TuningValue::Uint(cfg.text.json_schema_opt_prop_cutoff as u64)
        }
        "text.json_schema_max_items_unroll_cutoff" => {
            TuningValue::Uint(cfg.text.json_schema_max_items_unroll_cutoff as u64)
        }
        "text.grammar_cache_max_entries" => {
            TuningValue::Uint(cfg.text.grammar_cache_max_entries as u64)
        }
        "media.max_bytes" => TuningValue::Uint(cfg.media.max_bytes as u64),
        "media.max_decoded_pixels" => TuningValue::Uint(cfg.media.max_decoded_pixels),
        "media.max_decoded_video_pixels" => TuningValue::Uint(cfg.media.max_decoded_video_pixels),
        "media.max_video_source_frames" => {
            TuningValue::Uint(cfg.media.max_video_source_frames as u64)
        }
        "media.max_video_duration_seconds" => {
            TuningValue::Float(cfg.media.max_video_duration_seconds)
        }
        "media.remote_timeout_secs" => TuningValue::Uint(cfg.media.remote_timeout_secs),
        "media.remote_max_bytes" => TuningValue::Uint(cfg.media.remote_max_bytes as u64),
        "media.remote_max_redirects" => TuningValue::Uint(cfg.media.remote_max_redirects as u64),
        "media.remote_cache_max_bytes" => {
            TuningValue::Uint(cfg.media.remote_cache_max_bytes as u64)
        }
        "media.video_max_frames" => TuningValue::Uint(cfg.media.video_max_frames as u64),
        "media.video_fps" => TuningValue::Float(cfg.media.video_fps),
        "media.video_max_width" => TuningValue::Uint(u64::from(cfg.media.video_max_width)),
        "media.video_max_height" => TuningValue::Uint(u64::from(cfg.media.video_max_height)),
        "media.video_max_frame_bytes" => TuningValue::Uint(cfg.media.video_max_frame_bytes as u64),
        "media.pdf_max_render_aspect" => TuningValue::Float(cfg.media.pdf_max_render_aspect),
        "media.vision_max_aspect_ratio" => TuningValue::Float(cfg.media.vision_max_aspect_ratio),
        "models.vram_embed_headroom_bytes" => {
            TuningValue::Uint(cfg.models.vram_embed_headroom_bytes)
        }
        "models.force_embedding_host" => TuningValue::Bool(cfg.models.force_embedding_host),
        "models.ablate_gate_table_max_entries" => {
            TuningValue::Uint(cfg.models.ablate_gate_table_max_entries as u64)
        }
        "models.drafter_block_threads" => {
            TuningValue::Uint(u64::from(cfg.models.drafter_block_threads))
        }
        "models.drafter_default_mtp_steps" => {
            TuningValue::Uint(u64::from(cfg.models.drafter_default_mtp_steps))
        }
        "models.vision_max_merged_tokens" => {
            TuningValue::Uint(u64::from(cfg.models.vision_max_merged_tokens))
        }
        _ => return ext::get_value_ext(cfg, key),
    };
    Ok(val)
}

/// Sets a tunable value by dotted key without validating cross-field bounds yet.
pub fn set_value(cfg: &mut TuningConfig, key: &str, v: TuningValue) -> CoreResult<()> {
    match key {
        "core.nvrtc_opt_level" => cfg.core.nvrtc_opt_level = as_u32(v, key)?,
        "core.nvrtc_max_registers" => cfg.core.nvrtc_max_registers = as_u32(v, key)?,
        "core.nvrtc_dopt" => cfg.core.nvrtc_dopt = as_bool(v, key)?,
        "core.nvrtc_extra_vectorization" => cfg.core.nvrtc_extra_vectorization = as_bool(v, key)?,
        "core.nvrtc_fmad" => cfg.core.nvrtc_fmad = as_bool(v, key)?,
        "core.nvrtc_ftz" => cfg.core.nvrtc_ftz = as_bool(v, key)?,
        "core.vmm_use_recommended_granularity" => {
            cfg.core.vmm_use_recommended_granularity = as_bool(v, key)?
        }
        "core.vmm_chunk_granularity_mult" => {
            cfg.core.vmm_chunk_granularity_mult = as_usize(v, key)?
        }
        "core.past_budget_margin_bytes" => cfg.core.past_budget_margin_bytes = as_u64(v, key)?,
        "core.spill_tolerance_bytes" => cfg.core.spill_tolerance_bytes = as_u64(v, key)?,
        "core.direct_io_alignment" => cfg.core.direct_io_alignment = as_usize(v, key)?,
        "core.direct_io_max_win_chunk" => cfg.core.direct_io_max_win_chunk = as_usize(v, key)?,
        "ops.tiled_min_m" => cfg.ops.tiled_min_m = as_usize(v, key)?,
        "ops.gemv_vec4_max_m" => cfg.ops.gemv_vec4_max_m = as_usize(v, key)?,
        "ops.bf16_tc_bm" => cfg.ops.bf16_tc_bm = as_u32(v, key)?,
        "ops.bf16_tc_bn" => cfg.ops.bf16_tc_bn = as_u32(v, key)?,
        "ops.bf16_tc_bk" => cfg.ops.bf16_tc_bk = as_u32(v, key)?,
        "ops.bf16_tc_warps_m" => cfg.ops.bf16_tc_warps_m = as_u32(v, key)?,
        "ops.bf16_tc_warps_n" => cfg.ops.bf16_tc_warps_n = as_u32(v, key)?,
        "ops.quant_tc_bm" => cfg.ops.quant_tc_bm = as_u32(v, key)?,
        "ops.quant_tc_bn" => cfg.ops.quant_tc_bn = as_u32(v, key)?,
        "ops.quant_tc_bk" => cfg.ops.quant_tc_bk = as_u32(v, key)?,
        "ops.quant_tc_warps_m" => cfg.ops.quant_tc_warps_m = as_u32(v, key)?,
        "ops.quant_tc_warps_n" => cfg.ops.quant_tc_warps_n = as_u32(v, key)?,
        "ops.linear_block_threads" => cfg.ops.linear_block_threads = as_u32(v, key)?,
        "ops.linear_vec4_threads" => cfg.ops.linear_vec4_threads = as_u32(v, key)?,
        "ops.linear_fused_warp_threads" => cfg.ops.linear_fused_warp_threads = as_u32(v, key)?,
        "ops.adapters_block_threads" => cfg.ops.adapters_block_threads = as_u32(v, key)?,
        "ops.attention_block_threads" => cfg.ops.attention_block_threads = as_u32(v, key)?,
        "ops.elementwise_block_threads" => cfg.ops.elementwise_block_threads = as_u32(v, key)?,
        "ops.ggml_block_threads" => cfg.ops.ggml_block_threads = as_u32(v, key)?,
        "ops.kv_quant_block_threads" => cfg.ops.kv_quant_block_threads = as_u32(v, key)?,
        "ops.linear_attn_block_threads" => cfg.ops.linear_attn_block_threads = as_u32(v, key)?,
        "ops.gdn_block_min" => cfg.ops.gdn_block_min = as_u32(v, key)?,
        "ops.gdn_block_max" => cfg.ops.gdn_block_max = as_u32(v, key)?,
        "ops.lossless_block_threads" => cfg.ops.lossless_block_threads = as_u32(v, key)?,
        "ops.mixer_block_threads" => cfg.ops.mixer_block_threads = as_u32(v, key)?,
        "ops.mixer_scratch_alignment" => cfg.ops.mixer_scratch_alignment = as_usize(v, key)?,
        "ops.moe_block_threads" => cfg.ops.moe_block_threads = as_u32(v, key)?,
        "ops.argmax_block_threads" => cfg.ops.argmax_block_threads = as_u32(v, key)?,
        "ops.sample_block_threads" => cfg.ops.sample_block_threads = as_u32(v, key)?,
        "ops.sample_topk_iters" => cfg.ops.sample_topk_iters = as_u32(v, key)?,
        "ops.sample_topp_iters" => cfg.ops.sample_topp_iters = as_u32(v, key)?,
        "ops.norm_rope_block_threads" => cfg.ops.norm_rope_block_threads = as_u32(v, key)?,
        "ops.stream_mix_block_threads" => cfg.ops.stream_mix_block_threads = as_u32(v, key)?,
        "artifact.default_max_file_bytes" => cfg.artifact.default_max_file_bytes = as_u64(v, key)?,
        "artifact.reader_max_dir_bytes" => cfg.artifact.reader_max_dir_bytes = as_u64(v, key)?,
        "artifact.safetensors_max_header_bytes" => {
            cfg.artifact.safetensors_max_header_bytes = as_u64(v, key)?
        }
        "artifact.ablate_alpha_max" => cfg.artifact.ablate_alpha_max = as_f64(v, key)?,
        "artifact.ablate_min_norm" => cfg.artifact.ablate_min_norm = as_f64(v, key)?,
        "artifact.ablate_gate_unit_tolerance" => {
            cfg.artifact.ablate_gate_unit_tolerance = as_f64(v, key)?
        }
        "text.max_token_id" => cfg.text.max_token_id = as_i64(v, key)?,
        "text.bpe_min_capacity" => cfg.text.bpe_min_capacity = as_usize(v, key)?,
        "text.bpe_load_factor_divisor" => cfg.text.bpe_load_factor_divisor = as_usize(v, key)?,
        "text.json_schema_opt_prop_cutoff" => {
            cfg.text.json_schema_opt_prop_cutoff = as_usize(v, key)?
        }
        "text.json_schema_max_items_unroll_cutoff" => {
            cfg.text.json_schema_max_items_unroll_cutoff = as_usize(v, key)?
        }
        "text.grammar_cache_max_entries" => cfg.text.grammar_cache_max_entries = as_usize(v, key)?,
        "media.max_bytes" => cfg.media.max_bytes = as_usize(v, key)?,
        "media.max_decoded_pixels" => cfg.media.max_decoded_pixels = as_u64(v, key)?,
        "media.max_decoded_video_pixels" => cfg.media.max_decoded_video_pixels = as_u64(v, key)?,
        "media.max_video_source_frames" => cfg.media.max_video_source_frames = as_usize(v, key)?,
        "media.max_video_duration_seconds" => {
            cfg.media.max_video_duration_seconds = as_f64(v, key)?
        }
        "media.remote_timeout_secs" => cfg.media.remote_timeout_secs = as_u64(v, key)?,
        "media.remote_max_bytes" => cfg.media.remote_max_bytes = as_usize(v, key)?,
        "media.remote_max_redirects" => cfg.media.remote_max_redirects = as_usize(v, key)?,
        "media.remote_cache_max_bytes" => cfg.media.remote_cache_max_bytes = as_usize(v, key)?,
        "media.video_max_frames" => cfg.media.video_max_frames = as_usize(v, key)?,
        "media.video_fps" => cfg.media.video_fps = as_f64(v, key)?,
        "media.video_max_width" => cfg.media.video_max_width = as_u32(v, key)?,
        "media.video_max_height" => cfg.media.video_max_height = as_u32(v, key)?,
        "media.video_max_frame_bytes" => cfg.media.video_max_frame_bytes = as_usize(v, key)?,
        "media.pdf_max_render_aspect" => cfg.media.pdf_max_render_aspect = as_f64(v, key)?,
        "media.vision_max_aspect_ratio" => cfg.media.vision_max_aspect_ratio = as_f64(v, key)?,
        "models.vram_embed_headroom_bytes" => {
            cfg.models.vram_embed_headroom_bytes = as_u64(v, key)?
        }
        "models.force_embedding_host" => cfg.models.force_embedding_host = as_bool(v, key)?,
        "models.ablate_gate_table_max_entries" => {
            cfg.models.ablate_gate_table_max_entries = as_usize(v, key)?
        }
        "models.drafter_block_threads" => cfg.models.drafter_block_threads = as_u32(v, key)?,
        "models.drafter_default_mtp_steps" => {
            cfg.models.drafter_default_mtp_steps = as_u32(v, key)?
        }
        "models.vision_max_merged_tokens" => cfg.models.vision_max_merged_tokens = as_u32(v, key)?,
        _ => return ext::set_value_ext(cfg, key, v),
    }
    Ok(())
}
