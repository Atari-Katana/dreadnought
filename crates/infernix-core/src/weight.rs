//! Quantized weight formats (`QType`), storage layouts (`QuantLayout`), and geometry metadata.

use crate::error::{CoreError, CoreResult};

pub use crate::weight_geometry::{bf16_p12_geometry, weight_geometry, weight_scale_offset};

/// All 28 Infernix weight / block numeric formats (`src/core/weight.h`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u16)]
pub enum QType {
    Q4G64Fp16 = 0,
    Q5G64Fp16 = 1,
    Q6G64Fp16 = 2,
    Q8G32Fp16 = 3,
    Bf16 = 4,
    Fp32 = 5,
    Int32 = 6,
    Nvfp4 = 7,
    Fp8E4M3FnRowBf16 = 8,
    Nvfp4Mul = 9,
    GgmlQ2_0 = 10,
    GgmlQ4K = 11,
    GgmlQ5K = 12,
    GgmlQ6K = 13,
    GgmlIq2S = 14,
    GgmlIq3Xxs = 15,
    GgmlIq3S = 16,
    GgmlIq4Xs = 17,
    GgmlIq4Nl = 18,
    Fp8E4M3FnB128 = 19,
    Q2G64Fp16 = 20,
    Fp8E4M3FnG32E8M0 = 21,
    Fp8E4M3FnRowF32 = 22,
    Bf16P12 = 23,
    GgmlQ8_0 = 24,
    GgmlIq2Xxs = 25,
    GgmlIq2Xs = 26,
    GgmlQ5_0 = 27,
}

/// Returns whether `q` is a row-scaled FP8 format (`BF16` or `FP32` multiplier).
pub const fn is_fp8_row(q: QType) -> bool {
    matches!(q, QType::Fp8E4M3FnRowBf16 | QType::Fp8E4M3FnRowF32)
}

/// All 16 Infernix tensor storage layouts (`src/core/weight.h`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u16)]
pub enum QuantLayout {
    RowSplit = 0,
    Contiguous = 1,
    BlockScaleK16M128x4 = 2,
    RowScale = 3,
    ExpertRg16 = 4,
    GgmlRows = 5,
    GgmlExpertIq4Nl = 6,
    GgmlExpertQ2_0 = 7,
    Fp8ExpertB128 = 8,
    GgmlTiles16 = 9,
    G32ScaleRows16 = 10,
    Rg16 = 11,
    P12Rows = 12,
    Mxfp8ExpertRg16 = 13,
    GgmlExpertQ5_0 = 14,
    Q8Tiles16 = 15,
}

/// Returns true if `layout` stores a rank-2 GGML matrix.
pub const fn is_ggml_matrix_layout(layout: QuantLayout) -> bool {
    matches!(layout, QuantLayout::GgmlRows | QuantLayout::GgmlTiles16)
}

/// Returns true if `layout` stores a rank-3 MoE expert bank (`[experts, hidden, intermediate]`).
pub const fn is_expert_bank_layout(layout: QuantLayout) -> bool {
    matches!(
        layout,
        QuantLayout::ExpertRg16
            | QuantLayout::GgmlExpertIq4Nl
            | QuantLayout::GgmlExpertQ2_0
            | QuantLayout::GgmlExpertQ5_0
            | QuantLayout::Fp8ExpertB128
            | QuantLayout::Mxfp8ExpertRg16
    )
}

/// Complete computed plane offsets, strides, and byte lengths for a stored weight object.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WeightGeometry {
    pub format: QType,
    pub layout: QuantLayout,
    pub shape: Vec<u64>,
    pub elements: u64,
    pub padded_columns: u64,
    pub group_size: u64,
    pub alignment: u64,
    pub code_bytes_per_row: u64,
    pub high_bytes_per_row: u64,
    pub scale_bytes_per_row: u64,
    pub code_bytes: u64,
    pub high_offset: u64,
    pub high_bytes: u64,
    pub scale_offset: u64,
    pub scale_bytes: u64,
    pub divisor_offset: u64,
    pub escape_offset: u64,
    pub escape_bytes: u64,
    pub record_bytes: u64,
    pub record_stride: u64,
    pub bytes: u64,
}

impl WeightGeometry {
    pub(crate) fn base(format: QType, layout: QuantLayout, shape: Vec<u64>, elements: u64) -> Self {
        Self {
            format,
            layout,
            shape,
            elements,
            padded_columns: 0,
            group_size: 0,
            alignment: 256,
            code_bytes_per_row: 0,
            high_bytes_per_row: 0,
            scale_bytes_per_row: 0,
            code_bytes: 0,
            high_offset: 0,
            high_bytes: 0,
            scale_offset: 0,
            scale_bytes: 0,
            divisor_offset: 0,
            escape_offset: 0,
            escape_bytes: 0,
            record_bytes: 0,
            record_stride: 0,
            bytes: 0,
        }
    }
}

/// Computes logical element count for rank `0..=16` with strictly positive dimensions.
pub fn weight_element_count(shape: &[u64]) -> CoreResult<u64> {
    if shape.len() > 16 {
        return Err(CoreError::InvalidArgument("weight rank exceeds 16".into()));
    }
    let mut count = 1u64;
    for &dim in shape {
        if dim == 0 {
            return Err(CoreError::InvalidArgument(
                "weight dimensions must be positive".into(),
            ));
        }
        count = count
            .checked_mul(dim)
            .ok_or(CoreError::Overflow("weight element count multiplication"))?;
    }
    Ok(count)
}
