//! Native Rust quantization codecs for `convert-safetensors --dtype`
//! (`bf16`, `fp32`, `fp8`, `q8`, `q4`, `nvfp4`).

use infernix_artifact::safetensors::{SafetensorsDType, SafetensorsFile, SafetensorsTensor};
use infernix_core::dtype::{
    bf16_bits_to_f32, decode_e2m1_f64, decode_e4m3fn_f64, f32_to_bf16_bits, f32_to_fp16_bits,
    fp16_bits_to_f32,
};
use infernix_core::weight::{QType, QuantLayout, weight_geometry, weight_scale_offset};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TargetDType {
    Auto,
    Bf16,
    Fp32,
    Fp8,
    Q8,
    Q4,
    Nvfp4,
}

impl TargetDType {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "bf16" => Ok(Self::Bf16),
            "fp32" => Ok(Self::Fp32),
            "fp8" => Ok(Self::Fp8),
            "q8" => Ok(Self::Q8),
            "q4" => Ok(Self::Q4),
            "nvfp4" => Ok(Self::Nvfp4),
            other => Err(format!(
                "unknown --dtype '{other}' (expected bf16|fp32|fp8|q8|q4|nvfp4)"
            )),
        }
    }
}

fn is_float_dtype(d: SafetensorsDType) -> bool {
    matches!(
        d,
        SafetensorsDType::BF16
            | SafetensorsDType::F32
            | SafetensorsDType::F16
            | SafetensorsDType::F64
    )
}

fn is_embedding(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.contains("embed_tokens")
        || lower.contains("token_embedding")
        || lower.contains("wte")
        || lower.contains("wpe")
}

pub(crate) fn encode_f32_as_bf16_checked(name: &str, vals: &[f32]) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(vals.len().saturating_mul(2));
    for &v in vals {
        let bits = f32_to_bf16_bits(v);
        if !v.is_finite() || !bf16_bits_to_f32(bits).is_finite() {
            return Err(format!("tensor '{name}' contains non-finite BF16 weight"));
        }
        out.extend_from_slice(&bits.to_le_bytes());
    }
    Ok(out)
}

fn encode_dense_bf16(
    sf: &SafetensorsFile,
    src_name: &str,
    dst_name: &str,
    dtype: SafetensorsDType,
) -> Result<Vec<u8>, String> {
    if dtype == SafetensorsDType::BF16 {
        let raw = sf.read_raw(src_name).map_err(|e| e.to_string())?;
        if !raw
            .chunks_exact(2)
            .all(|c| bf16_bits_to_f32(u16::from_le_bytes([c[0], c[1]])).is_finite())
        {
            return Err(format!("tensor '{dst_name}' contains non-finite weight"));
        }
        return Ok(raw);
    }
    let vals = sf.read_f32(src_name).map_err(|e| e.to_string())?;
    encode_f32_as_bf16_checked(dst_name, &vals)
}

fn encode_dense_fp32(
    sf: &SafetensorsFile,
    src_name: &str,
    dst_name: &str,
    dtype: SafetensorsDType,
) -> Result<Vec<u8>, String> {
    if dtype == SafetensorsDType::F32 {
        let raw = sf.read_raw(src_name).map_err(|e| e.to_string())?;
        if !raw
            .chunks_exact(4)
            .all(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]).is_finite())
        {
            return Err(format!("tensor '{dst_name}' contains non-finite weight"));
        }
        return Ok(raw);
    }
    let vals = sf.read_f32(src_name).map_err(|e| e.to_string())?;
    if !vals.iter().all(|v| v.is_finite()) {
        return Err(format!("tensor '{dst_name}' contains non-finite weight"));
    }
    let mut out = Vec::with_capacity(vals.len() * 4);
    for v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    Ok(out)
}

fn encode_e4m3fn_nonneg_f64(mag: f64) -> u8 {
    if mag <= 0.0 || mag.is_nan() {
        return 0;
    }
    let mut best_code = 0u8;
    let mut best_err = f64::INFINITY;
    for code in 0u8..=0x7E {
        let v = decode_e4m3fn_f64(code).unwrap();
        let err = (v - mag).abs();
        if err < best_err {
            best_err = err;
            best_code = code;
        }
    }
    best_code
}

fn encode_e4m3fn_f64(x: f64) -> u8 {
    let mag_code = encode_e4m3fn_nonneg_f64(x.abs());
    if mag_code == 0 {
        0
    } else if x < 0.0 {
        mag_code | 0x80
    } else {
        mag_code
    }
}

fn encode_e2m1_f64(x: f64) -> u8 {
    let ax = x.abs();
    let mut best = 0u8;
    let mut best_err = f64::INFINITY;
    for idx in 0u8..8 {
        let err = (decode_e2m1_f64(idx) - ax).abs();
        if err < best_err {
            best_err = err;
            best = idx;
        }
    }
    if best == 0 || x >= 0.0 {
        best
    } else {
        best | 0x08
    }
}

fn quantize_fp8_row(vals: &[f32], n: u64, k: u64) -> Result<Vec<u8>, String> {
    let geom = weight_geometry(QType::Fp8E4M3FnRowBf16, QuantLayout::RowScale, &[n, k])
        .map_err(|e| e.to_string())?;
    let mut out = vec![0u8; geom.bytes as usize];
    let scale_off = geom.scale_offset as usize;
    let (nu, ku) = (n as usize, k as usize);
    for r in 0..nu {
        let row = &vals[r * ku..(r + 1) * ku];
        let max_abs = row.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
        let raw_scale = if max_abs == 0.0 { 0.0 } else { max_abs / 448.0 };
        let s_bits = if raw_scale == 0.0 {
            0
        } else {
            f32_to_bf16_bits(raw_scale).min(0x7F7F)
        };
        out[scale_off + r * 2..scale_off + r * 2 + 2].copy_from_slice(&s_bits.to_le_bytes());
        let scale = f64::from(bf16_bits_to_f32(s_bits));
        if scale > 0.0 {
            for (c, &v) in row.iter().enumerate() {
                out[r * ku + c] = encode_e4m3fn_f64(f64::from(v) / scale);
            }
        }
    }
    Ok(out)
}

fn quantize_row_split(vals: &[f32], n: u64, k: u64, qtype: QType) -> Result<Vec<u8>, String> {
    let geom = weight_geometry(qtype, QuantLayout::RowSplit, &[n, k]).map_err(|e| e.to_string())?;
    let mut out = vec![0u8; geom.bytes as usize];
    let gsz = geom.group_size as usize;
    let code_row = geom.code_bytes_per_row as usize;
    let scale_row = geom.scale_bytes_per_row as usize;
    let scale_off = geom.scale_offset as usize;
    let (nu, ku) = (n as usize, k as usize);
    let max_q = if qtype == QType::Q8G32Fp16 {
        127.0_f32
    } else {
        7.0_f32
    };
    for r in 0..nu {
        let row = &vals[r * ku..(r + 1) * ku];
        for g in 0..ku.div_ceil(gsz) {
            let c0 = g * gsz;
            let c1 = (c0 + gsz).min(ku);
            let max_abs = row[c0..c1].iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
            let raw_scale = if max_abs == 0.0 { 0.0 } else { max_abs / max_q };
            let s_bits = if raw_scale == 0.0 {
                0
            } else {
                f32_to_fp16_bits(raw_scale).min(0x7BFF)
            };
            let s_pos = scale_off + r * scale_row + g * 2;
            out[s_pos..s_pos + 2].copy_from_slice(&s_bits.to_le_bytes());
            let scale = fp16_bits_to_f32(s_bits);
            if scale == 0.0 {
                continue;
            }
            let inv = 1.0_f32 / scale;
            for (elem, &v) in row[c0..c1].iter().enumerate() {
                if qtype == QType::Q8G32Fp16 {
                    let q = (v * inv).round().clamp(-127.0, 127.0) as i8;
                    out[r * code_row + c0 + elem] = q as u8;
                } else {
                    let q = (v * inv).round().clamp(-8.0, 7.0) as i8;
                    let nib = (q as u8) & 0x0F;
                    let idx = r * code_row + g * 32 + elem / 2;
                    if elem.is_multiple_of(2) {
                        out[idx] |= nib;
                    } else {
                        out[idx] |= nib << 4;
                    }
                }
            }
        }
    }
    Ok(out)
}

fn quantize_nvfp4(vals: &[f32], n: u64, k: u64) -> Result<Vec<u8>, String> {
    let geom = weight_geometry(QType::Nvfp4Mul, QuantLayout::BlockScaleK16M128x4, &[n, k])
        .map_err(|e| e.to_string())?;
    let mut out = vec![0u8; geom.bytes as usize];
    let global_max = vals
        .iter()
        .map(|v| f64::from(v.abs()))
        .fold(0.0_f64, f64::max);
    let coeff: f32 = if global_max == 0.0 {
        1.0
    } else {
        ((global_max / (6.0 * 448.0)) as f32).max(f32::MIN_POSITIVE)
    };
    let d_off = geom.divisor_offset as usize;
    out[d_off..d_off + 4].copy_from_slice(&coeff.to_le_bytes());

    let ku = k as usize;
    let code_row = ku / 2;
    for r in 0..n {
        let row = &vals[(r as usize) * ku..((r as usize) + 1) * ku];
        for g in 0..(k / 16) {
            let c0 = (g as usize) * 16;
            let g_max = row[c0..c0 + 16]
                .iter()
                .map(|v| f64::from(v.abs()))
                .fold(0.0_f64, f64::max);
            let raw_scale = if g_max == 0.0 {
                0.0
            } else {
                g_max / (6.0 * f64::from(coeff))
            };
            let s_byte = encode_e4m3fn_nonneg_f64(raw_scale);
            let s_off = weight_scale_offset(&geom, r, g).map_err(|e| e.to_string())? as usize;
            out[s_off] = s_byte;
            let s_val = decode_e4m3fn_f64(s_byte).unwrap_or(0.0) * f64::from(coeff);
            if s_val == 0.0 {
                continue;
            }
            for elem in 0..16 {
                let nib = encode_e2m1_f64(f64::from(row[c0 + elem]) / s_val);
                let byte_idx = (r as usize) * code_row + (c0 + elem) / 2;
                if (c0 + elem).is_multiple_of(2) {
                    out[byte_idx] |= nib;
                } else {
                    out[byte_idx] |= nib << 4;
                }
            }
        }
    }
    Ok(out)
}

pub fn plan_tensor_spec(
    name: &str,
    t: &SafetensorsTensor,
    target: TargetDType,
) -> Result<(QType, QuantLayout), String> {
    if !is_float_dtype(t.dtype) {
        return Err(format!(
            "tensor '{name}': dtype {:?} not supported in convert-safetensors",
            t.dtype
        ));
    }
    let dense = if t.dtype == SafetensorsDType::F32 {
        (QType::Fp32, QuantLayout::Contiguous)
    } else {
        (QType::Bf16, QuantLayout::Contiguous)
    };
    match target {
        TargetDType::Auto => {
            if is_embedding(name) {
                Ok((QType::Bf16, QuantLayout::Contiguous))
            } else {
                Ok(dense)
            }
        }
        TargetDType::Bf16 => Ok((QType::Bf16, QuantLayout::Contiguous)),
        TargetDType::Fp32 => Ok((QType::Fp32, QuantLayout::Contiguous)),
        TargetDType::Fp8 | TargetDType::Q8 | TargetDType::Q4 | TargetDType::Nvfp4 => {
            if is_embedding(name) {
                return Ok((QType::Bf16, QuantLayout::Contiguous));
            }
            if t.shape.len() != 2 {
                return Ok(dense);
            }
            let (qtype, layout) = match target {
                TargetDType::Fp8 => (QType::Fp8E4M3FnRowBf16, QuantLayout::RowScale),
                TargetDType::Q8 => (QType::Q8G32Fp16, QuantLayout::RowSplit),
                TargetDType::Q4 => (QType::Q4G64Fp16, QuantLayout::RowSplit),
                TargetDType::Nvfp4 => (QType::Nvfp4Mul, QuantLayout::BlockScaleK16M128x4),
                _ => unreachable!(),
            };
            if weight_geometry(qtype, layout, &t.shape).is_ok() {
                Ok((qtype, layout))
            } else {
                Ok((QType::Bf16, QuantLayout::Contiguous))
            }
        }
    }
}

pub(crate) fn quantize_f32_2d(
    name: &str,
    vals: &[f32],
    n: u64,
    k: u64,
    qtype: QType,
) -> Result<Vec<u8>, String> {
    let expected = usize::try_from(n.saturating_mul(k))
        .map_err(|_| format!("tensor '{name}': shape [{n}, {k}] overflows usize"))?;
    if vals.len() != expected {
        return Err(format!(
            "tensor '{name}': element count {} != {n}*{k}",
            vals.len()
        ));
    }
    if !vals.iter().all(|v| v.is_finite()) {
        return Err(format!("tensor '{name}' contains non-finite weight"));
    }
    match qtype {
        QType::Bf16 => encode_f32_as_bf16_checked(name, vals),
        QType::Fp32 => Ok(vals.iter().flat_map(|&v| v.to_le_bytes()).collect()),
        QType::Fp8E4M3FnRowBf16 => quantize_fp8_row(vals, n, k),
        QType::Q8G32Fp16 | QType::Q4G64Fp16 => quantize_row_split(vals, n, k, qtype),
        QType::Nvfp4Mul => quantize_nvfp4(vals, n, k),
        other => Err(format!("tensor '{name}': unsupported qtype {other:?}")),
    }
}

pub(crate) fn convert_tensor_planned(
    sf: &SafetensorsFile,
    src_name: &str,
    dst_name: &str,
    t: &SafetensorsTensor,
    qtype: QType,
    layout: QuantLayout,
) -> Result<Vec<u8>, String> {
    match (qtype, layout) {
        (QType::Bf16, QuantLayout::Contiguous) => {
            encode_dense_bf16(sf, src_name, dst_name, t.dtype)
        }
        (QType::Fp32, QuantLayout::Contiguous) => {
            encode_dense_fp32(sf, src_name, dst_name, t.dtype)
        }
        (QType::Fp8E4M3FnRowBf16, QuantLayout::RowScale)
        | (QType::Q8G32Fp16, QuantLayout::RowSplit)
        | (QType::Q4G64Fp16, QuantLayout::RowSplit)
        | (QType::Nvfp4Mul, QuantLayout::BlockScaleK16M128x4) => {
            if t.shape.len() != 2 {
                return Err(format!("tensor '{dst_name}': expected rank-2 shape"));
            }
            let vals = sf.read_f32(src_name).map_err(|e| e.to_string())?;
            quantize_f32_2d(dst_name, &vals, t.shape[0], t.shape[1], qtype)
        }
        other => Err(format!("tensor '{dst_name}': unexpected plan {other:?}")),
    }
}

pub fn convert_tensor(
    sf: &SafetensorsFile,
    name: &str,
    t: &SafetensorsTensor,
    target: TargetDType,
) -> Result<(QType, QuantLayout, Vec<u8>), String> {
    let (qtype, layout) = plan_tensor_spec(name, t, target)?;
    let payload = convert_tensor_planned(sf, name, name, t, qtype, layout)?;
    Ok((qtype, layout, payload))
}
