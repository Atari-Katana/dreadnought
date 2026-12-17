//! Exact layout geometry and scale offset calculations for [`QType`] and [`QuantLayout`].

use crate::error::{CoreError, CoreResult};
use crate::ggml::{
    ggml_block_bytes, ggml_block_elems, ggml_expert_down_format, is_ggml, is_ggml_expert_gate_up,
    is_ggml_expert_layout, is_ggml_expert_only,
};
use crate::weight::{
    QType, QuantLayout, WeightGeometry, is_expert_bank_layout, is_fp8_row, is_ggml_matrix_layout,
    weight_element_count,
};

fn c_add(a: u64, b: u64) -> CoreResult<u64> {
    a.checked_add(b)
        .ok_or(CoreError::Overflow("weight geometry addition"))
}

fn c_mul(a: u64, b: u64) -> CoreResult<u64> {
    a.checked_mul(b)
        .ok_or(CoreError::Overflow("weight geometry multiplication"))
}

fn align_up(n: u64, alignment: u64) -> CoreResult<u64> {
    Ok(c_add(n, alignment - 1)? / alignment * alignment)
}

fn word_bytes(format: QType) -> CoreResult<u64> {
    match format {
        QType::Bf16 => Ok(2),
        QType::Fp32 | QType::Int32 => Ok(4),
        _ => Err(CoreError::InvalidArgument(
            "direct weight requires BF16, FP32, or INT32".into(),
        )),
    }
}

/// Geometry for load-time packed `bf16_p12` (`P12Rows`) matrices.
pub fn bf16_p12_geometry(n: u64, k: u64, escapes: u64) -> CoreResult<WeightGeometry> {
    if n == 0 || k == 0 || !k.is_multiple_of(8) {
        return Err(CoreError::InvalidArgument(
            "bf16_p12 needs [n, k] with k a multiple of 8".into(),
        ));
    }
    if escapes >= (1u64 << 24) {
        return Err(CoreError::InvalidArgument(
            "bf16_p12 holds at most 2^24 - 1 escapes per parent".into(),
        ));
    }
    let elements = c_mul(n, k)?;
    let mut out = WeightGeometry::base(QType::Bf16P12, QuantLayout::P12Rows, vec![n, k], elements);
    out.padded_columns = k;
    out.code_bytes_per_row = k;
    out.high_bytes_per_row = k / 2;
    out.code_bytes = elements;
    out.high_offset = align_up(out.code_bytes, 256)?;
    out.high_bytes = elements / 2;
    out.scale_offset = align_up(c_add(out.high_offset, out.high_bytes)?, 256)?;
    out.scale_bytes = c_mul(c_add(n, 1)?, 4)?;
    out.escape_offset = align_up(c_add(out.scale_offset, out.scale_bytes)?, 256)?;
    out.escape_bytes = c_mul(escapes, 4)?;
    out.bytes = c_add(out.escape_offset, out.escape_bytes)?;
    Ok(out)
}

/// Computes exact encoded layout geometry for `(format, layout, shape)`.
pub fn weight_geometry(
    format: QType,
    layout: QuantLayout,
    shape: &[u64],
) -> CoreResult<WeightGeometry> {
    let elements = weight_element_count(shape)?;
    let mut out = WeightGeometry::base(format, layout, shape.to_vec(), elements);

    if layout == QuantLayout::Contiguous {
        let wb = word_bytes(format)?;
        out.code_bytes = c_mul(elements, wb)?;
        out.bytes = out.code_bytes;
        if shape.len() == 2 {
            out.padded_columns = shape[1];
            out.code_bytes_per_row = c_mul(shape[1], wb)?;
        }
        return Ok(out);
    }

    if is_expert_bank_layout(layout) {
        return expert_bank_geometry(format, layout, shape, out);
    }

    if shape.len() != 2 {
        return Err(CoreError::InvalidArgument(
            "quantized weight must be a rank-2 matrix".into(),
        ));
    }

    if is_ggml_matrix_layout(layout) {
        return ggml_matrix_geometry(format, layout, shape[0], shape[1], out);
    }

    let (n, k) = (shape[0], shape[1]);
    out.padded_columns = k;
    match layout {
        QuantLayout::RowSplit => {
            let (group_size, code_per_group, high_per_group) = match format {
                QType::Q2G64Fp16 => (64u64, 16u64, 0u64),
                QType::Q4G64Fp16 => (64, 32, 0),
                QType::Q5G64Fp16 => (64, 32, 8),
                QType::Q6G64Fp16 => (64, 32, 16),
                QType::Q8G32Fp16 => (32, 32, 0),
                _ => {
                    return Err(CoreError::InvalidArgument(
                        "RowSplit requires a grouped integer format".into(),
                    ));
                }
            };
            out.group_size = group_size;
            out.padded_columns = align_up(k, 128)?;
            let groups = out.padded_columns / group_size;
            out.code_bytes_per_row = c_mul(groups, code_per_group)?;
            out.high_bytes_per_row = c_mul(groups, high_per_group)?;
            out.scale_bytes_per_row = c_mul(groups, 2)?;
            out.code_bytes = c_mul(n, out.code_bytes_per_row)?;
            out.high_offset = align_up(out.code_bytes, 256)?;
            out.high_bytes = c_mul(n, out.high_bytes_per_row)?;
            out.scale_offset = c_add(out.high_offset, align_up(out.high_bytes, 256)?)?;
        }
        QuantLayout::RowScale => {
            if !is_fp8_row(format) {
                return Err(CoreError::InvalidArgument(
                    "RowScale requires row-scaled FP8".into(),
                ));
            }
            out.group_size = k;
            out.code_bytes_per_row = k;
            out.scale_bytes_per_row = if format == QType::Fp8E4M3FnRowF32 {
                4
            } else {
                2
            };
            out.code_bytes = elements;
            out.scale_offset = align_up(out.code_bytes, 256)?;
        }
        QuantLayout::Rg16 => {
            if format != QType::Nvfp4Mul || !n.is_multiple_of(16) || !k.is_multiple_of(16) {
                return Err(CoreError::InvalidArgument(
                    "nvfp4_rg16_v1 requires nvfp4_mul with N%16=0 and K%16=0".into(),
                ));
            }
            out.group_size = 16;
            out.code_bytes = c_mul(c_mul(n / 16, k / 16)?, 144)?;
            out.scale_offset = out.code_bytes;
            out.divisor_offset = align_up(out.code_bytes, 256)?;
            out.bytes = c_add(out.divisor_offset, 4)?;
            return Ok(out);
        }
        QuantLayout::G32ScaleRows16 => {
            if format != QType::Fp8E4M3FnG32E8M0 || !n.is_multiple_of(16) || !k.is_multiple_of(32) {
                return Err(CoreError::InvalidArgument(
                    "g32_scale_rows16_v1 requires fp8_e4m3fn_g32_e8m0 with N%16=0 and K%32=0"
                        .into(),
                ));
            }
            out.group_size = 32;
            out.code_bytes_per_row = k;
            out.scale_bytes_per_row = k / 32;
            out.code_bytes = elements;
            out.scale_offset = align_up(out.code_bytes, 256)?;
        }
        QuantLayout::Q8Tiles16 => {
            if format != QType::Q8G32Fp16 || !n.is_multiple_of(16) || !k.is_multiple_of(32) {
                return Err(CoreError::InvalidArgument(
                    "q8_tiles16 requires Q8_G32_FP16 with N%16=0 and K%32=0".into(),
                ));
            }
            out.group_size = 32;
            out.code_bytes_per_row = k;
            out.scale_bytes_per_row = k / 16;
            out.code_bytes = elements;
            out.scale_offset = align_up(out.code_bytes, 256)?;
        }
        QuantLayout::BlockScaleK16M128x4 => {
            if (format != QType::Nvfp4 && format != QType::Nvfp4Mul)
                || !n.is_multiple_of(128)
                || !k.is_multiple_of(64)
            {
                return Err(CoreError::InvalidArgument(
                    "NVFP4 BlockScale requires nvfp4 or nvfp4_mul with N%128=0 and K%64=0".into(),
                ));
            }
            out.group_size = 16;
            out.code_bytes_per_row = k / 2;
            out.scale_bytes_per_row = k / 16;
            out.code_bytes = elements / 2;
            out.scale_offset = align_up(out.code_bytes, 256)?;
        }
        _ => {
            return Err(CoreError::InvalidArgument(
                "unsupported matrix quantized weight layout".into(),
            ));
        }
    }

    out.scale_bytes = c_mul(n, out.scale_bytes_per_row)?;
    out.bytes = c_add(out.scale_offset, out.scale_bytes)?;
    if layout == QuantLayout::BlockScaleK16M128x4 {
        out.divisor_offset = out.bytes;
        out.bytes = c_add(out.bytes, 4)?;
    }
    Ok(out)
}

fn ggml_matrix_geometry(
    format: QType,
    layout: QuantLayout,
    n: u64,
    k: u64,
    mut out: WeightGeometry,
) -> CoreResult<WeightGeometry> {
    let block_elems = ggml_block_elems(format) as u64;
    if !is_ggml(format) || block_elems == 0 || !k.is_multiple_of(block_elems) {
        return Err(CoreError::InvalidArgument(
            "ggml_rows_v1 requires a ggml format and whole blocks per row".into(),
        ));
    }
    if is_ggml_expert_only(format) {
        return Err(CoreError::InvalidArgument(
            "IQ2_XXS, IQ2_XS and Q5_0 are expert-bank formats only".into(),
        ));
    }
    let tiles = layout == QuantLayout::GgmlTiles16;
    if tiles && block_elems != 256 {
        return Err(CoreError::InvalidArgument(
            "ggml_tiles16_v1 requires a ggml format of 256-element blocks".into(),
        ));
    }
    out.padded_columns = k;
    out.group_size = block_elems;
    out.code_bytes_per_row = c_mul(k / block_elems, ggml_block_bytes(format) as u64)?;
    let rows = if tiles { n.div_ceil(16) * 16 } else { n };
    out.code_bytes = c_mul(rows, out.code_bytes_per_row)?;
    out.scale_offset = out.code_bytes;
    out.bytes = out.code_bytes;
    Ok(out)
}

fn expert_bank_geometry(
    format: QType,
    layout: QuantLayout,
    shape: &[u64],
    mut out: WeightGeometry,
) -> CoreResult<WeightGeometry> {
    if shape.len() != 3 {
        return Err(CoreError::InvalidArgument(
            "expert bank requires rank-3 shape [experts, hidden, intermediate]".into(),
        ));
    }
    let (experts, hidden, inter) = (shape[0], shape[1], shape[2]);
    out.alignment = 4096;

    if layout == QuantLayout::ExpertRg16 {
        if format != QType::Nvfp4Mul || !hidden.is_multiple_of(16) || !inter.is_multiple_of(16) {
            return Err(CoreError::InvalidArgument(
                "nvfp4_expert_rg16_v1 requires nvfp4_mul with H%16=0 and I%16=0".into(),
            ));
        }
        let gate_up = c_mul(c_mul(2 * inter / 16, hidden / 16)?, 144)?;
        let down = c_mul(c_mul(hidden / 16, inter / 16)?, 144)?;
        out.group_size = 16;
        out.record_bytes = c_add(gate_up, down)?;
        out.record_stride = align_up(out.record_bytes, 4096)?;
        out.code_bytes = c_mul(experts, out.record_stride)?;
        out.scale_offset = out.code_bytes;
        out.scale_bytes = c_mul(experts, 12)?;
        out.bytes = c_add(out.scale_offset, out.scale_bytes)?;
        return Ok(out);
    }

    if layout == QuantLayout::Mxfp8ExpertRg16 {
        if format != QType::Fp8E4M3FnG32E8M0
            || !hidden.is_multiple_of(32)
            || !inter.is_multiple_of(32)
        {
            return Err(CoreError::InvalidArgument(
                "mxfp8_expert_rg16_v1 requires fp8_e4m3fn_g32_e8m0 with H%32=0 and I%32=0".into(),
            ));
        }
        let gate_up = c_mul(c_mul(2 * inter / 16, hidden / 32)?, 528)?;
        let down = c_mul(c_mul(hidden / 16, inter / 32)?, 528)?;
        out.group_size = 32;
        out.record_bytes = c_add(gate_up, down)?;
        out.record_stride = align_up(out.record_bytes, 4096)?;
        out.code_bytes = c_mul(experts, out.record_stride)?;
        out.scale_offset = out.code_bytes;
        out.bytes = out.code_bytes;
        return Ok(out);
    }

    if is_ggml_expert_layout(layout) {
        let down = ggml_expert_down_format(layout);
        let gu_elems = ggml_block_elems(format) as u64;
        let dn_elems = ggml_block_elems(down) as u64;
        if !is_ggml_expert_gate_up(format)
            || !hidden.is_multiple_of(gu_elems)
            || !inter.is_multiple_of(dn_elems)
        {
            return Err(CoreError::InvalidArgument(
                "ggml expert bank requires valid gate/up and down formats with whole blocks".into(),
            ));
        }
        let gate_row = c_mul(hidden / gu_elems, ggml_block_bytes(format) as u64)?;
        let down_row = c_mul(inter / dn_elems, ggml_block_bytes(down) as u64)?;
        out.group_size = gu_elems;
        out.code_bytes_per_row = gate_row;
        out.high_bytes_per_row = down_row;
        out.record_bytes = c_add(c_mul(2, c_mul(inter, gate_row)?)?, c_mul(hidden, down_row)?)?;
        out.record_stride = align_up(out.record_bytes, 4096)?;
        out.code_bytes = c_mul(experts, out.record_stride)?;
        out.scale_offset = out.code_bytes;
        out.bytes = out.code_bytes;
        return Ok(out);
    }

    if layout == QuantLayout::Fp8ExpertB128 {
        if format != QType::Fp8E4M3FnB128
            || !hidden.is_multiple_of(128)
            || !inter.is_multiple_of(128)
        {
            return Err(CoreError::InvalidArgument(
                "fp8_expert_b128_v1 requires fp8_e4m3fn_b128 with H%128=0 and I%128=0".into(),
            ));
        }
        let tiles = c_mul(hidden / 128, inter / 128)?;
        out.group_size = 128;
        out.code_bytes_per_row = hidden;
        out.high_bytes_per_row = inter;
        out.record_bytes = c_add(
            c_mul(3, c_mul(hidden, inter)?)?,
            c_mul(3, c_mul(tiles, 2)?)?,
        )?;
        out.record_stride = align_up(out.record_bytes, 4096)?;
        out.code_bytes = c_mul(experts, out.record_stride)?;
        out.scale_offset = out.code_bytes;
        out.bytes = out.code_bytes;
        return Ok(out);
    }

    Err(CoreError::InvalidArgument(
        "unknown expert bank layout".into(),
    ))
}

/// Byte offset of scale `(row, group)` inside a rank-2 quantized parent buffer.
pub fn weight_scale_offset(geometry: &WeightGeometry, row: u64, group: u64) -> CoreResult<u64> {
    if geometry.shape.len() != 2
        || geometry.group_size == 0
        || row >= geometry.shape[0]
        || group >= geometry.padded_columns / geometry.group_size
    {
        return Err(CoreError::InvalidArgument(
            "weight scale coordinate exceeds its parent".into(),
        ));
    }
    if geometry.layout == QuantLayout::BlockScaleK16M128x4 {
        let inner = row % 128;
        let k_tiles = geometry.shape[1] / 64;
        return Ok(geometry.scale_offset
            + (row / 128 * k_tiles + group / 4) * 512
            + (inner % 32) * 16
            + (inner / 32) * 4
            + (group % 4));
    }
    if geometry.layout == QuantLayout::Q8Tiles16 {
        let inner = row % 16;
        let groups = geometry.shape[1] / 32;
        return Ok(geometry.scale_offset
            + (row / 16 * groups + group) * 32
            + ((inner % 8) * 2 + inner / 8) * 2);
    }
    Ok(geometry.scale_offset + row * geometry.scale_bytes_per_row + group * 2)
}
