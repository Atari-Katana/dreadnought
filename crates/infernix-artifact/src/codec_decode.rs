//! Independent CPU `f64` reference decoders for persistent dense tensor codecs
//! (`contiguous_le_v1`, `row_split_k128_v1`, `block_scale_k16_m128x4_v1`,
//! `row_scale_v1`, `g32_scale_rows16_v1`, `nvfp4_rg16_v1`).

use half::f16;
use infernix_core::dtype::{
    bf16_bits_to_f32, decode_e2m1_f64, decode_e4m3fn_f64, decode_ue8m0_f64,
};
use infernix_core::weight::{
    QType, QuantLayout, WeightGeometry, weight_geometry, weight_scale_offset,
};

use crate::error::{ArtifactError, ArtifactResult};

pub(crate) fn check_payload_len(
    label: &str,
    payload: &[u8],
    geom: &WeightGeometry,
) -> ArtifactResult<()> {
    let expected = usize::try_from(geom.bytes)
        .map_err(|_| ArtifactError::InvalidArtifact(format!("{label}: payload exceeds usize")))?;
    if payload.len() != expected {
        return Err(ArtifactError::InvalidArtifact(format!(
            "{label}: payload has {} bytes, expected {expected}",
            payload.len()
        )));
    }
    Ok(())
}

pub(crate) fn validate_nvfp4_scale(word: u8, label: &str) -> ArtifactResult<f64> {
    if (word & 0x80) != 0 || word == 0x7F {
        return Err(ArtifactError::InvalidArtifact(format!(
            "{label}: NVFP4 scale 0x{word:02X} must be nonnegative finite E4M3FN"
        )));
    }
    decode_e4m3fn_f64(word)
        .ok_or_else(|| ArtifactError::InvalidArtifact(format!("{label}: invalid E4M3FN word")))
}

pub(crate) fn validate_e4m3fn_code(word: u8, label: &str) -> ArtifactResult<f64> {
    decode_e4m3fn_f64(word).ok_or_else(|| {
        ArtifactError::InvalidArtifact(format!("{label}: invalid E4M3FN NaN code 0x{word:02X}"))
    })
}

pub(crate) fn read_positive_f32_le(bytes: &[u8], label: &str) -> ArtifactResult<f64> {
    let raw: [u8; 4] = bytes[..4]
        .try_into()
        .map_err(|_| ArtifactError::InvalidArtifact(format!("{label}: truncated FP32 word")))?;
    let val = f32::from_le_bytes(raw);
    if !val.is_finite() || val <= 0.0 {
        return Err(ArtifactError::InvalidArtifact(format!(
            "{label}: matrix coefficient {val} must be finite and positive"
        )));
    }
    Ok(f64::from(val))
}

/// Decodes `contiguous_le_v1` tensors (`bf16`, `fp32`, `int32`) to exact `f64` values.
pub fn decode_direct_f64(qtype: QType, shape: &[u64], payload: &[u8]) -> ArtifactResult<Vec<f64>> {
    let geom = weight_geometry(qtype, QuantLayout::Contiguous, shape)?;
    check_payload_len("direct", payload, &geom)?;
    let n = geom.elements as usize;
    let mut out = Vec::with_capacity(n);
    match qtype {
        QType::Bf16 => {
            for chunk in payload.chunks_exact(2) {
                let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                out.push(f64::from(bf16_bits_to_f32(bits)));
            }
        }
        QType::Fp32 => {
            for chunk in payload.chunks_exact(4) {
                let val = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                out.push(f64::from(val));
            }
        }
        QType::Int32 => {
            for chunk in payload.chunks_exact(4) {
                let val = i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                out.push(f64::from(val));
            }
        }
        other => {
            return Err(ArtifactError::InvalidArtifact(format!(
                "unsupported direct format {other:?}"
            )));
        }
    }
    Ok(out)
}

#[inline]
fn sign_extend(val: u8, bits: u8) -> i32 {
    let sign = 1u8 << (bits - 1);
    if (val & sign) != 0 {
        i32::from(val) - (1i32 << bits)
    } else {
        i32::from(val)
    }
}

/// Decodes `row_split_k128_v1` integer grouped matrices (`Q2`, `Q4`, `Q5`, `Q6`, `Q8`) to `f64`.
pub fn decode_row_split_f64(
    qtype: QType,
    n: u64,
    k: u64,
    payload: &[u8],
) -> ArtifactResult<Vec<f64>> {
    let geom = weight_geometry(qtype, QuantLayout::RowSplit, &[n, k])?;
    check_payload_len("row_split", payload, &geom)?;
    let group_size = geom.group_size as usize;
    let code_row_bytes = geom.code_bytes_per_row as usize;
    let high_row_bytes = geom.high_bytes_per_row as usize;
    let scale_row_bytes = geom.scale_bytes_per_row as usize;
    let high_off = geom.high_offset as usize;
    let scale_off = geom.scale_offset as usize;

    let mut out = Vec::with_capacity((n * k) as usize);
    for r in 0..(n as usize) {
        for c in 0..(k as usize) {
            let group = c / group_size;
            let elem = c % group_size;
            let s_idx = scale_off + r * scale_row_bytes + group * 2;
            let scale =
                f64::from(f16::from_le_bytes([payload[s_idx], payload[s_idx + 1]]).to_f32());

            let code: i32 = match qtype {
                QType::Q8G32Fp16 => i32::from(payload[r * code_row_bytes + c] as i8),
                QType::Q2G64Fp16 => {
                    let b = payload[r * code_row_bytes + group * 16 + elem / 4];
                    let u = (b >> ((elem % 4) * 2)) & 0x03;
                    sign_extend(u, 2)
                }
                QType::Q4G64Fp16 => {
                    let b = payload[r * code_row_bytes + group * 32 + elem / 2];
                    let u = if elem.is_multiple_of(2) {
                        b & 0x0F
                    } else {
                        b >> 4
                    };
                    sign_extend(u, 4)
                }
                QType::Q5G64Fp16 => {
                    let b = payload[r * code_row_bytes + group * 32 + elem / 2];
                    let low = if elem.is_multiple_of(2) {
                        b & 0x0F
                    } else {
                        b >> 4
                    };
                    let h = (payload[high_off + r * high_row_bytes + group * 8 + elem / 8]
                        >> (elem % 8))
                        & 0x01;
                    sign_extend(low | (h << 4), 5)
                }
                QType::Q6G64Fp16 => {
                    let b = payload[r * code_row_bytes + group * 32 + elem / 2];
                    let low = if elem.is_multiple_of(2) {
                        b & 0x0F
                    } else {
                        b >> 4
                    };
                    let bit_pos = elem * 2;
                    let h = (payload[high_off + r * high_row_bytes + group * 16 + bit_pos / 8]
                        >> (bit_pos % 8))
                        & 0x03;
                    sign_extend(low | (h << 4), 6)
                }
                _ => {
                    return Err(ArtifactError::InvalidArtifact(
                        "row_split decoder requires Q2/Q4/Q5/Q6/Q8".into(),
                    ));
                }
            };
            out.push(f64::from(code) * scale);
        }
    }
    Ok(out)
}

/// Decodes `block_scale_k16_m128x4_v1` (`nvfp4` divisor and `nvfp4_mul` multiplier) to `f64`.
pub fn decode_nvfp4_block_scale_f64(
    qtype: QType,
    n: u64,
    k: u64,
    payload: &[u8],
) -> ArtifactResult<Vec<f64>> {
    let geom = weight_geometry(qtype, QuantLayout::BlockScaleK16M128x4, &[n, k])?;
    check_payload_len("nvfp4_block_scale", payload, &geom)?;
    let coeff = read_positive_f32_le(&payload[geom.divisor_offset as usize..], "nvfp4 coeff")?;
    let multiply = qtype == QType::Nvfp4Mul;
    let code_row_bytes = (k / 2) as usize;

    let mut out = Vec::with_capacity((n * k) as usize);
    for r in 0..n {
        let mut group_scales = Vec::with_capacity((k / 16) as usize);
        for g in 0..(k / 16) {
            let s_off = weight_scale_offset(&geom, r, g)? as usize;
            group_scales.push(validate_nvfp4_scale(payload[s_off], "nvfp4_block_scale")?);
        }
        let row_base = (r as usize) * code_row_bytes;
        for c in 0..(k as usize) {
            let byte = payload[row_base + c / 2];
            let nib = if c.is_multiple_of(2) {
                byte & 0x0F
            } else {
                byte >> 4
            };
            let w = decode_e2m1_f64(nib) * group_scales[c / 16];
            out.push(if multiply { w * coeff } else { w / coeff });
        }
    }
    Ok(out)
}

/// Decodes `row_scale_v1` (`fp8_e4m3fn_row_bf16` and `fp8_e4m3fn_row_f32`) to `f64`.
pub fn decode_fp8_row_scale_f64(
    qtype: QType,
    n: u64,
    k: u64,
    payload: &[u8],
) -> ArtifactResult<Vec<f64>> {
    let geom = weight_geometry(qtype, QuantLayout::RowScale, &[n, k])?;
    check_payload_len("fp8_row_scale", payload, &geom)?;
    let scale_off = geom.scale_offset as usize;
    let is_f32 = qtype == QType::Fp8E4M3FnRowF32;

    let mut out = Vec::with_capacity((n * k) as usize);
    for r in 0..(n as usize) {
        let scale: f64 = if is_f32 {
            let p = scale_off + r * 4;
            let bits =
                u32::from_le_bytes([payload[p], payload[p + 1], payload[p + 2], payload[p + 3]]);
            if (bits & 0x8000_0000) != 0 || (bits & 0x7F80_0000) == 0x7F80_0000 {
                return Err(ArtifactError::InvalidArtifact(
                    "fp8_row_scale requires nonnegative finite FP32 scales".into(),
                ));
            }
            f64::from(f32::from_bits(bits))
        } else {
            let p = scale_off + r * 2;
            let bits = u16::from_le_bytes([payload[p], payload[p + 1]]);
            if (bits & 0x8000) != 0 || (bits & 0x7F80) == 0x7F80 {
                return Err(ArtifactError::InvalidArtifact(
                    "fp8_row_scale requires nonnegative finite BF16 scales".into(),
                ));
            }
            f64::from(bf16_bits_to_f32(bits))
        };

        let row_base = r * (k as usize);
        for c in 0..(k as usize) {
            let word = payload[row_base + c];
            let val = validate_e4m3fn_code(word, "fp8_row_scale")?;
            if scale == 0.0 && (word & 0x7F) != 0 {
                return Err(ArtifactError::InvalidArtifact(
                    "zero row scale admits only signed-zero FP8 codes".into(),
                ));
            }
            out.push(val * scale);
        }
    }
    Ok(out)
}

/// Decodes `g32_scale_rows16_v1` (`fp8_e4m3fn_g32_e8m0`) to `f64`.
pub fn decode_fp8_g32_rows16_f64(n: u64, k: u64, payload: &[u8]) -> ArtifactResult<Vec<f64>> {
    let geom = weight_geometry(
        QType::Fp8E4M3FnG32E8M0,
        QuantLayout::G32ScaleRows16,
        &[n, k],
    )?;
    check_payload_len("fp8_g32_rows16", payload, &geom)?;
    let scale_off = geom.scale_offset as usize;
    let groups = (k / 32) as usize;

    let mut out = Vec::with_capacity((n * k) as usize);
    for r in 0..(n as usize) {
        let tile = r / 16;
        let row_in_tile = r % 16;
        let mut group_scales = Vec::with_capacity(groups);
        for g in 0..groups {
            let s_byte = payload[scale_off + (tile * groups + g) * 16 + row_in_tile];
            if !(3..=246).contains(&s_byte) {
                return Err(ArtifactError::InvalidArtifact(format!(
                    "fp8_g32 UE8M0 scale {s_byte} outside [3, 246]"
                )));
            }
            let val = decode_ue8m0_f64(s_byte).ok_or_else(|| {
                ArtifactError::InvalidArtifact(format!("invalid UE8M0 word 0x{s_byte:02X}"))
            })?;
            group_scales.push(val);
        }
        let row_base = r * (k as usize);
        for c in 0..(k as usize) {
            let code = validate_e4m3fn_code(payload[row_base + c], "fp8_g32_rows16")?;
            out.push(code * group_scales[c / 32]);
        }
    }
    Ok(out)
}

/// Decodes one `[rows, k]` plane of 144-byte `rg16` units (`rows % 16 == 0`, `k % 16 == 0`).
pub(crate) fn decode_rg16_units_f64(
    units: &[u8],
    rows: usize,
    k: usize,
    multiplier: f64,
    label: &str,
) -> ArtifactResult<Vec<f64>> {
    let g_count = rows / 16;
    let b_count = k / 16;
    let expected = g_count * b_count * 144;
    if units.len() != expected {
        return Err(ArtifactError::InvalidArtifact(format!(
            "{label}: expected {expected} rg16 unit bytes, got {}",
            units.len()
        )));
    }
    let mut out = vec![0.0f64; rows * k];
    for g in 0..g_count {
        for b in 0..b_count {
            let unit = &units[(g * b_count + b) * 144..][..144];
            let mut scales = [0.0f64; 16];
            for r_in in 0..16 {
                scales[r_in] = validate_nvfp4_scale(unit[128 + r_in], label)?;
            }
            for q in 0..4 {
                let quad = &unit[q * 32..][..32];
                for (j, &byte) in quad.iter().enumerate() {
                    let row_half = j / 4;
                    let kk = j % 4;
                    let col = b * 16 + q * 4 + kk;
                    let r_lo = g * 16 + row_half;
                    let r_hi = g * 16 + 8 + row_half;
                    out[r_lo * k + col] =
                        decode_e2m1_f64(byte & 0x0F) * scales[row_half] * multiplier;
                    out[r_hi * k + col] =
                        decode_e2m1_f64(byte >> 4) * scales[8 + row_half] * multiplier;
                }
            }
        }
    }
    Ok(out)
}

/// Decodes dense `nvfp4_rg16_v1` (`nvfp4_mul` in `Rg16` units) to `f64`.
pub fn decode_nvfp4_rg16_f64(n: u64, k: u64, payload: &[u8]) -> ArtifactResult<Vec<f64>> {
    let geom = weight_geometry(QType::Nvfp4Mul, QuantLayout::Rg16, &[n, k])?;
    check_payload_len("nvfp4_rg16", payload, &geom)?;
    let mult = read_positive_f32_le(&payload[geom.divisor_offset as usize..], "nvfp4_rg16 mult")?;
    decode_rg16_units_f64(
        &payload[..geom.code_bytes as usize],
        n as usize,
        k as usize,
        mult,
        "nvfp4_rg16",
    )
}
