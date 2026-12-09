//! Persistent v3 tensor format and layout names mapped directly to core
//! [`QType`] and [`QuantLayout`] enums (`26` persistent formats, `14` layouts).

use infernix_core::weight::{QType, QuantLayout, WeightGeometry, weight_geometry};

use crate::error::{ArtifactError, ArtifactResult};
use crate::schema::TensorObject;

/// Fixed object encoding identifier for raw resource blobs (`ResourceObject`).
pub const RAW_BYTES_ENCODING: &str = "raw_bytes_v1";

/// Parses one of the `26` persistent v3 tensor format strings (`src/artifact/formats.cpp`).
pub fn parse_format_name(name: &str) -> ArtifactResult<QType> {
    match name {
        "bf16" => Ok(QType::Bf16),
        "fp32" => Ok(QType::Fp32),
        "int32" => Ok(QType::Int32),
        "q2_g64_fp16" => Ok(QType::Q2G64Fp16),
        "q4_g64_fp16" => Ok(QType::Q4G64Fp16),
        "q5_g64_fp16" => Ok(QType::Q5G64Fp16),
        "q6_g64_fp16" => Ok(QType::Q6G64Fp16),
        "q8_g32_fp16" => Ok(QType::Q8G32Fp16),
        "nvfp4" => Ok(QType::Nvfp4),
        "fp8_e4m3fn_row_bf16" => Ok(QType::Fp8E4M3FnRowBf16),
        "nvfp4_mul" => Ok(QType::Nvfp4Mul),
        "ggml_q2_0" => Ok(QType::GgmlQ2_0),
        "ggml_q5_0" => Ok(QType::GgmlQ5_0),
        "ggml_q4_k" => Ok(QType::GgmlQ4K),
        "ggml_q5_k" => Ok(QType::GgmlQ5K),
        "ggml_q6_k" => Ok(QType::GgmlQ6K),
        "ggml_iq2_xxs" => Ok(QType::GgmlIq2Xxs),
        "ggml_iq2_xs" => Ok(QType::GgmlIq2Xs),
        "ggml_iq2_s" => Ok(QType::GgmlIq2S),
        "ggml_iq3_xxs" => Ok(QType::GgmlIq3Xxs),
        "ggml_iq3_s" => Ok(QType::GgmlIq3S),
        "ggml_iq4_xs" => Ok(QType::GgmlIq4Xs),
        "ggml_iq4_nl" => Ok(QType::GgmlIq4Nl),
        "fp8_e4m3fn_b128" => Ok(QType::Fp8E4M3FnB128),
        "fp8_e4m3fn_g32_e8m0" => Ok(QType::Fp8E4M3FnG32E8M0),
        "fp8_e4m3fn_row_f32" => Ok(QType::Fp8E4M3FnRowF32),
        _ => Err(ArtifactError::InvalidArtifact(format!(
            "unsupported persistent tensor format '{name}'"
        ))),
    }
}

/// Returns the canonical persistent v3 string name for a [`QType`], or fails for runtime-only formats.
pub fn format_name(qtype: QType) -> ArtifactResult<&'static str> {
    match qtype {
        QType::Bf16 => Ok("bf16"),
        QType::Fp32 => Ok("fp32"),
        QType::Int32 => Ok("int32"),
        QType::Q2G64Fp16 => Ok("q2_g64_fp16"),
        QType::Q4G64Fp16 => Ok("q4_g64_fp16"),
        QType::Q5G64Fp16 => Ok("q5_g64_fp16"),
        QType::Q6G64Fp16 => Ok("q6_g64_fp16"),
        QType::Q8G32Fp16 => Ok("q8_g32_fp16"),
        QType::Nvfp4 => Ok("nvfp4"),
        QType::Fp8E4M3FnRowBf16 => Ok("fp8_e4m3fn_row_bf16"),
        QType::Nvfp4Mul => Ok("nvfp4_mul"),
        QType::GgmlQ2_0 => Ok("ggml_q2_0"),
        QType::GgmlQ5_0 => Ok("ggml_q5_0"),
        QType::GgmlQ4K => Ok("ggml_q4_k"),
        QType::GgmlQ5K => Ok("ggml_q5_k"),
        QType::GgmlQ6K => Ok("ggml_q6_k"),
        QType::GgmlIq2Xxs => Ok("ggml_iq2_xxs"),
        QType::GgmlIq2Xs => Ok("ggml_iq2_xs"),
        QType::GgmlIq2S => Ok("ggml_iq2_s"),
        QType::GgmlIq3Xxs => Ok("ggml_iq3_xxs"),
        QType::GgmlIq3S => Ok("ggml_iq3_s"),
        QType::GgmlIq4Xs => Ok("ggml_iq4_xs"),
        QType::GgmlIq4Nl => Ok("ggml_iq4_nl"),
        QType::Fp8E4M3FnB128 => Ok("fp8_e4m3fn_b128"),
        QType::Fp8E4M3FnG32E8M0 => Ok("fp8_e4m3fn_g32_e8m0"),
        QType::Fp8E4M3FnRowF32 => Ok("fp8_e4m3fn_row_f32"),
        other => Err(ArtifactError::InvalidArtifact(format!(
            "format {other:?} has no persistent v3 encoding"
        ))),
    }
}

/// Parses one of the `14` persistent v3 tensor layout strings (`src/artifact/formats.cpp`).
pub fn parse_layout_name(name: &str) -> ArtifactResult<QuantLayout> {
    match name {
        "contiguous_le_v1" => Ok(QuantLayout::Contiguous),
        "row_split_k128_v1" => Ok(QuantLayout::RowSplit),
        "row_scale_v1" => Ok(QuantLayout::RowScale),
        "block_scale_k16_m128x4_v1" => Ok(QuantLayout::BlockScaleK16M128x4),
        "nvfp4_expert_rg16_v1" => Ok(QuantLayout::ExpertRg16),
        "ggml_rows_v1" => Ok(QuantLayout::GgmlRows),
        "ggml_expert_iq4_nl_v1" => Ok(QuantLayout::GgmlExpertIq4Nl),
        "ggml_expert_q2_0_v1" => Ok(QuantLayout::GgmlExpertQ2_0),
        "ggml_expert_q5_0_v1" => Ok(QuantLayout::GgmlExpertQ5_0),
        "fp8_expert_b128_v1" => Ok(QuantLayout::Fp8ExpertB128),
        "ggml_tiles16_v1" => Ok(QuantLayout::GgmlTiles16),
        "g32_scale_rows16_v1" => Ok(QuantLayout::G32ScaleRows16),
        "nvfp4_rg16_v1" => Ok(QuantLayout::Rg16),
        "mxfp8_expert_rg16_v1" => Ok(QuantLayout::Mxfp8ExpertRg16),
        _ => Err(ArtifactError::InvalidArtifact(format!(
            "unsupported persistent tensor layout '{name}'"
        ))),
    }
}

/// Returns the canonical persistent v3 string name for a [`QuantLayout`].
pub fn layout_name(layout: QuantLayout) -> ArtifactResult<&'static str> {
    match layout {
        QuantLayout::Contiguous => Ok("contiguous_le_v1"),
        QuantLayout::RowSplit => Ok("row_split_k128_v1"),
        QuantLayout::RowScale => Ok("row_scale_v1"),
        QuantLayout::BlockScaleK16M128x4 => Ok("block_scale_k16_m128x4_v1"),
        QuantLayout::ExpertRg16 => Ok("nvfp4_expert_rg16_v1"),
        QuantLayout::GgmlRows => Ok("ggml_rows_v1"),
        QuantLayout::GgmlExpertIq4Nl => Ok("ggml_expert_iq4_nl_v1"),
        QuantLayout::GgmlExpertQ2_0 => Ok("ggml_expert_q2_0_v1"),
        QuantLayout::GgmlExpertQ5_0 => Ok("ggml_expert_q5_0_v1"),
        QuantLayout::Fp8ExpertB128 => Ok("fp8_expert_b128_v1"),
        QuantLayout::GgmlTiles16 => Ok("ggml_tiles16_v1"),
        QuantLayout::G32ScaleRows16 => Ok("g32_scale_rows16_v1"),
        QuantLayout::Rg16 => Ok("nvfp4_rg16_v1"),
        QuantLayout::Mxfp8ExpertRg16 => Ok("mxfp8_expert_rg16_v1"),
        other => Err(ArtifactError::InvalidArtifact(format!(
            "layout {other:?} has no persistent v3 encoding"
        ))),
    }
}

/// Validates and computes [`WeightGeometry`] for a declared `TensorObject`, verifying exact
/// byte length and object offset alignment (`src/artifact/layouts.cpp`).
pub fn describe_tensor(object: &TensorObject) -> ArtifactResult<WeightGeometry> {
    let qtype = parse_format_name(&object.format)?;
    let layout = parse_layout_name(&object.layout)?;
    let geometry = weight_geometry(qtype, layout, &object.shape)?;
    if geometry.bytes != object.bytes || !object.offset.is_multiple_of(geometry.alignment) {
        return Err(ArtifactError::InvalidArtifact(format!(
            "{}: encoded size ({}) or offset ({}) differs from layout (expected bytes={}, align={})",
            object.id, object.bytes, object.offset, geometry.bytes, geometry.alignment
        )));
    }
    Ok(geometry)
}
