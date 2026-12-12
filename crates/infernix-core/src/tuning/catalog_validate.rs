//! Validation rules enforcing mathematical, CUDA, and cross-field invariants on `TuningConfig`.

#[path = "catalog_validate_ext.rs"]
mod ext;

use super::TuningConfig;

fn check_pow2_u64(errs: &mut Vec<String>, key: &str, v: usize, min: usize, max: usize) {
    if !v.is_power_of_two() || v < min || v > max {
        errs.push(format!(
            "{key}={v} must be a power of two in [{min}, {max}]"
        ));
    }
}

fn check_mult32(errs: &mut Vec<String>, key: &str, v: u32, min: u32, max: u32) {
    if v < min || v > max || !v.is_multiple_of(32) {
        errs.push(format!(
            "{key}={v} must be a multiple of 32 in [{min}, {max}]"
        ));
    }
}

fn check_range_u64(errs: &mut Vec<String>, key: &str, v: u64, min: u64, max: u64) {
    if v < min || v > max {
        errs.push(format!("{key}={v} out of range [{min}, {max}]"));
    }
}

fn check_range_f64(errs: &mut Vec<String>, key: &str, v: f64, min: f64, max: f64, open_lo: bool) {
    if !v.is_finite() || v > max || (open_lo && v <= min) || (!open_lo && v < min) {
        errs.push(format!("{key}={v} invalid (range [{min}, {max}])"));
    }
}

fn validate_tc_tile(errs: &mut Vec<String>, prefix: &str, tile: [u32; 5], bk_mult: u32) {
    let [bm, bn, bk, wm, wn] = tile;
    if wm == 0 || wn == 0 || wm * wn * 32 > 1024 {
        errs.push(format!(
            "{prefix}: warps_m*warps_n*32 must be in [32, 1024]"
        ));
    }
    let m_per_warp = 16 * wm;
    let n_per_warp = 8 * wn;
    if bm == 0 || !bm.is_multiple_of(m_per_warp) {
        errs.push(format!(
            "{prefix}_bm={bm} must be positive multiple of {m_per_warp}"
        ));
    }
    if bn == 0 || !bn.is_multiple_of(n_per_warp) {
        errs.push(format!(
            "{prefix}_bn={bn} must be positive multiple of {n_per_warp}"
        ));
    }
    if bk == 0 || !bk.is_multiple_of(bk_mult) || !bk.is_multiple_of(16) {
        errs.push(format!(
            "{prefix}_bk={bk} must be positive multiple of {bk_mult}"
        ));
    }
    let smem = u64::from(bm + bn) * u64::from(bk + 8) * 2;
    if smem > 48 * 1024 {
        errs.push(format!(
            "{prefix}: static shared memory {smem} B exceeds 48 KiB"
        ));
    }
}

fn validate_catalog_bounds(cfg: &TuningConfig, errs: &mut Vec<String>) {
    for desc in super::all_descriptors() {
        let val = match super::get_value(cfg, desc.key) {
            Ok(v) => v,
            Err(err) => {
                errs.push(format!("{}: {err}", desc.key));
                continue;
            }
        };
        match (desc.bounds, val) {
            (super::TunableBounds::Bool, super::TuningValue::Bool(_)) => {}
            (super::TunableBounds::IntRange { min, max }, super::TuningValue::Int(i)) => {
                if i < min || i > max {
                    errs.push(format!("{}={i} out of bounds [{min}, {max}]", desc.key));
                }
            }
            (super::TunableBounds::UintRange { min, max }, super::TuningValue::Uint(u)) => {
                if u < min || u > max {
                    errs.push(format!("{}={u} out of bounds [{min}, {max}]", desc.key));
                }
            }
            (super::TunableBounds::FloatRange { min, max }, super::TuningValue::Float(f)) => {
                if !f.is_finite() || f < min || f > max {
                    errs.push(format!("{}={f} invalid (bounds [{min}, {max}])", desc.key));
                }
            }
            (super::TunableBounds::PowerOfTwoRange { min, max }, super::TuningValue::Uint(u)) => {
                if !u.is_power_of_two() || u < min || u > max {
                    errs.push(format!(
                        "{}={u} must be power of two in [{min}, {max}]",
                        desc.key
                    ));
                }
            }
            (
                super::TunableBounds::MultipleOfRange { step, min, max },
                super::TuningValue::Uint(u),
            ) => {
                if u < min || u > max || (step > 0 && !u.is_multiple_of(step)) {
                    errs.push(format!(
                        "{}={u} must be multiple of {step} in [{min}, {max}]",
                        desc.key
                    ));
                }
            }
            (super::TunableBounds::Enum { options }, super::TuningValue::String(ref s)) => {
                if !options.contains(&s.as_str()) {
                    errs.push(format!("{}={s:?} must be one of {options:?}", desc.key));
                }
            }
            (super::TunableBounds::FreeString, super::TuningValue::String(_)) => {}
            (super::TunableBounds::StringList, super::TuningValue::StringList(_)) => {}
            _ => errs.push(format!(
                "{} value variant mismatch for descriptor",
                desc.key
            )),
        }
    }
}

/// Validates every field and cross-field invariant in `cfg`.
pub fn validate_config(cfg: &TuningConfig) -> Result<(), Vec<String>> {
    let mut e = Vec::new();
    validate_catalog_bounds(cfg, &mut e);
    validate_core_ops(cfg, &mut e);
    validate_data_models(cfg, &mut e);
    ext::validate_runtime(cfg, &mut e);
    ext::validate_service_tools(cfg, &mut e);
    if e.is_empty() { Ok(()) } else { Err(e) }
}

fn validate_core_ops(cfg: &TuningConfig, e: &mut Vec<String>) {
    let c = &cfg.core;
    check_range_u64(
        e,
        "core.nvrtc_opt_level",
        u64::from(c.nvrtc_opt_level),
        0,
        4,
    );
    if c.nvrtc_max_registers != 0 && (c.nvrtc_max_registers < 16 || c.nvrtc_max_registers > 255) {
        e.push("core.nvrtc_max_registers must be 0 or in [16, 255]".into());
    }
    check_range_u64(
        e,
        "core.vmm_chunk_granularity_mult",
        c.vmm_chunk_granularity_mult as u64,
        1,
        64,
    );
    check_pow2_u64(
        e,
        "core.direct_io_alignment",
        c.direct_io_alignment,
        4096,
        1 << 20,
    );
    if c.direct_io_max_win_chunk < 4096
        || c.direct_io_max_win_chunk > 2_147_479_552
        || !c.direct_io_max_win_chunk.is_multiple_of(4096)
    {
        e.push("core.direct_io_max_win_chunk must be 4096-aligned in [4096, 2147479552]".into());
    }

    let o = &cfg.ops;
    check_range_u64(e, "ops.tiled_min_m", o.tiled_min_m as u64, 1, 32);
    check_range_u64(e, "ops.gemv_vec4_max_m", o.gemv_vec4_max_m as u64, 0, 16);
    validate_tc_tile(
        e,
        "ops.bf16_tc",
        [
            o.bf16_tc_bm,
            o.bf16_tc_bn,
            o.bf16_tc_bk,
            o.bf16_tc_warps_m,
            o.bf16_tc_warps_n,
        ],
        16,
    );
    validate_tc_tile(
        e,
        "ops.quant_tc",
        [
            o.quant_tc_bm,
            o.quant_tc_bn,
            o.quant_tc_bk,
            o.quant_tc_warps_m,
            o.quant_tc_warps_n,
        ],
        64,
    );
    for (k, v) in [
        ("ops.linear_block_threads", o.linear_block_threads),
        ("ops.linear_vec4_threads", o.linear_vec4_threads),
        ("ops.linear_fused_warp_threads", o.linear_fused_warp_threads),
        ("ops.adapters_block_threads", o.adapters_block_threads),
        ("ops.attention_block_threads", o.attention_block_threads),
        ("ops.elementwise_block_threads", o.elementwise_block_threads),
        ("ops.ggml_block_threads", o.ggml_block_threads),
        ("ops.kv_quant_block_threads", o.kv_quant_block_threads),
        ("ops.linear_attn_block_threads", o.linear_attn_block_threads),
        ("ops.gdn_block_min", o.gdn_block_min),
        ("ops.gdn_block_max", o.gdn_block_max),
        ("ops.lossless_block_threads", o.lossless_block_threads),
        ("ops.mixer_block_threads", o.mixer_block_threads),
        ("ops.moe_block_threads", o.moe_block_threads),
        ("ops.argmax_block_threads", o.argmax_block_threads),
        ("ops.sample_block_threads", o.sample_block_threads),
        ("ops.norm_rope_block_threads", o.norm_rope_block_threads),
        ("ops.stream_mix_block_threads", o.stream_mix_block_threads),
    ] {
        check_mult32(e, k, v, 32, 1024);
    }
    if o.gdn_block_min > o.gdn_block_max {
        e.push("ops.gdn_block_min must be <= ops.gdn_block_max".into());
    }
    check_pow2_u64(
        e,
        "ops.mixer_scratch_alignment",
        o.mixer_scratch_alignment,
        16,
        4096,
    );
    check_range_u64(
        e,
        "ops.sample_topk_iters",
        u64::from(o.sample_topk_iters),
        1,
        32,
    );
    check_range_u64(
        e,
        "ops.sample_topp_iters",
        u64::from(o.sample_topp_iters),
        1,
        32,
    );
}

fn validate_data_models(cfg: &TuningConfig, e: &mut Vec<String>) {
    let a = &cfg.artifact;
    if a.default_max_file_bytes < 1 << 20
        || a.reader_max_dir_bytes < 1024
        || a.safetensors_max_header_bytes < 1024
    {
        e.push("artifact byte limits too small".into());
    }
    check_range_f64(
        e,
        "artifact.ablate_alpha_max",
        a.ablate_alpha_max,
        0.0,
        64.0,
        true,
    );
    check_range_f64(
        e,
        "artifact.ablate_min_norm",
        a.ablate_min_norm,
        0.0,
        1.0,
        true,
    );
    check_range_f64(
        e,
        "artifact.ablate_gate_unit_tolerance",
        a.ablate_gate_unit_tolerance,
        0.0,
        0.1,
        true,
    );

    let t = &cfg.text;
    if t.max_token_id < 256 || t.max_token_id > i32::MAX as i64 {
        e.push("text.max_token_id must be in [256, i32::MAX]".into());
    }
    check_pow2_u64(e, "text.bpe_min_capacity", t.bpe_min_capacity, 2, 65536);
    check_range_u64(
        e,
        "text.bpe_load_factor_divisor",
        t.bpe_load_factor_divisor as u64,
        2,
        16,
    );
    check_range_u64(
        e,
        "text.json_schema_opt_prop_cutoff",
        t.json_schema_opt_prop_cutoff as u64,
        0,
        12,
    );
    check_range_u64(
        e,
        "text.json_schema_max_items_unroll_cutoff",
        t.json_schema_max_items_unroll_cutoff as u64,
        0,
        64,
    );

    let m = &cfg.media;
    if m.max_bytes == 0
        || m.max_decoded_pixels == 0
        || m.max_decoded_video_pixels == 0
        || m.max_video_source_frames == 0
        || m.remote_timeout_secs == 0
        || m.remote_max_bytes == 0
        || m.video_max_frames == 0
        || m.video_max_width == 0
        || m.video_max_height == 0
        || m.video_max_frame_bytes < 3
    {
        e.push("media limits must be positive".into());
    }
    check_range_f64(
        e,
        "media.max_video_duration_seconds",
        m.max_video_duration_seconds,
        0.0,
        86400.0,
        true,
    );
    check_range_u64(
        e,
        "media.remote_max_redirects",
        m.remote_max_redirects as u64,
        0,
        20,
    );
    check_range_f64(e, "media.video_fps", m.video_fps, 0.0, 120.0, true);
    check_range_f64(
        e,
        "media.pdf_max_render_aspect",
        m.pdf_max_render_aspect,
        1.0,
        10000.0,
        true,
    );
    check_range_f64(
        e,
        "media.vision_max_aspect_ratio",
        m.vision_max_aspect_ratio,
        1.0,
        10000.0,
        true,
    );

    let mo = &cfg.models;
    if mo.ablate_gate_table_max_entries == 0
        || mo.drafter_default_mtp_steps == 0
        || mo.vision_max_merged_tokens == 0
    {
        e.push("models limits must be >= 1".into());
    }
    check_mult32(
        e,
        "models.drafter_block_threads",
        mo.drafter_block_threads,
        32,
        1024,
    );
}
