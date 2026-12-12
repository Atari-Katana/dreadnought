//! Native Rust quantization codecs for `convert-safetensors --dtype`
//! (`bf16`, `fp32`, `fp8`, `q8`, `q4`, `nvfp4`).

use infernix_artifact::safetensors::{SafetensorsDType, SafetensorsFile, SafetensorsTensor};
use infernix_core::dtype::{
    bf16_bits_to_f32, decode_e4m3fn_f64, f32_abs_to_e4m3fn_u8, f32_to_bf16_bits,
    f32_to_e2m1_nibble, f32_to_e4m3fn_u8, f32_to_fp16_bits, fp16_bits_to_f32,
};
use infernix_core::weight::{QType, QuantLayout, weight_geometry};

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

fn worker_count(units: usize) -> usize {
    let configured = infernix_core::tuning::active_tuning()
        .tools
        .quantize_threads as usize;
    let base = if configured > 0 {
        configured
    } else {
        std::thread::available_parallelism().map_or(1, |n| n.get())
    };
    base.min(units.max(1)).max(1)
}

fn quantize_fp8_row(vals: &[f32], n: u64, k: u64) -> Result<Vec<u8>, String> {
    let geom = weight_geometry(QType::Fp8E4M3FnRowBf16, QuantLayout::RowScale, &[n, k])
        .map_err(|e| e.to_string())?;
    let mut out = vec![0u8; geom.bytes as usize];
    let scale_off = geom.scale_offset as usize;
    let (nu, ku) = (n as usize, k as usize);
    let (code_part, scale_tail) = out.split_at_mut(scale_off);
    let rows_per = nu.div_ceil(worker_count(nu));
    std::thread::scope(|s| {
        for ((v_blk, c_blk), s_blk) in vals
            .chunks(rows_per * ku)
            .zip(code_part[..nu * ku].chunks_mut(rows_per * ku))
            .zip(scale_tail[..nu * 2].chunks_mut(rows_per * 2))
        {
            s.spawn(move || {
                for ((row, c_row), s_row) in v_blk
                    .chunks_exact(ku)
                    .zip(c_blk.chunks_exact_mut(ku))
                    .zip(s_blk.chunks_exact_mut(2))
                {
                    let max_abs = row.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
                    let raw_scale = if max_abs == 0.0 { 0.0 } else { max_abs / 448.0 };
                    let s_bits = if raw_scale == 0.0 {
                        0
                    } else {
                        f32_to_bf16_bits(raw_scale).min(0x7F7F)
                    };
                    s_row.copy_from_slice(&s_bits.to_le_bytes());
                    let scale = bf16_bits_to_f32(s_bits);
                    if scale > 0.0 {
                        let inv_scale = 1.0_f32 / scale;
                        for (dst, &v) in c_row.iter_mut().zip(row.iter()) {
                            *dst = f32_to_e4m3fn_u8(v * inv_scale);
                        }
                    }
                }
            });
        }
    });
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
    let (code_part, scale_tail) = out.split_at_mut(scale_off);
    let rows_per = nu.div_ceil(worker_count(nu));
    std::thread::scope(|s| {
        for ((v_blk, c_blk), s_blk) in vals
            .chunks(rows_per * ku)
            .zip(code_part[..nu * code_row].chunks_mut(rows_per * code_row))
            .zip(scale_tail[..nu * scale_row].chunks_mut(rows_per * scale_row))
        {
            s.spawn(move || {
                for ((row, c_row), s_row) in v_blk
                    .chunks_exact(ku)
                    .zip(c_blk.chunks_exact_mut(code_row))
                    .zip(s_blk.chunks_exact_mut(scale_row))
                {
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
                        s_row[g * 2..g * 2 + 2].copy_from_slice(&s_bits.to_le_bytes());
                        let scale = fp16_bits_to_f32(s_bits);
                        if scale == 0.0 {
                            continue;
                        }
                        let inv = 1.0_f32 / scale;
                        for (elem, &v) in row[c0..c1].iter().enumerate() {
                            if qtype == QType::Q8G32Fp16 {
                                let q = (v * inv).round().clamp(-127.0, 127.0) as i8;
                                c_row[c0 + elem] = q as u8;
                            } else {
                                let q = (v * inv).round().clamp(-8.0, 7.0) as i8;
                                let nib = (q as u8) & 0x0F;
                                let idx = g * 32 + elem / 2;
                                if elem.is_multiple_of(2) {
                                    c_row[idx] |= nib;
                                } else {
                                    c_row[idx] |= nib << 4;
                                }
                            }
                        }
                    }
                }
            });
        }
    });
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

    let (nu, ku) = (n as usize, k as usize);
    let code_row = ku / 2;
    let n_tiles = nu / 128;
    let k_tiles = ku / 64;
    let tile_scale_bytes = k_tiles * 512;
    let tiles_per = n_tiles.div_ceil(worker_count(n_tiles));
    let (code_part, rest) = out.split_at_mut(geom.scale_offset as usize);
    let scale_part = &mut rest[..n_tiles * tile_scale_bytes];
    std::thread::scope(|s| {
        for ((v_blk, c_blk), s_blk) in vals
            .chunks(tiles_per * 128 * ku)
            .zip(code_part[..nu * code_row].chunks_mut(tiles_per * 128 * code_row))
            .zip(scale_part.chunks_mut(tiles_per * tile_scale_bytes))
        {
            s.spawn(move || {
                for (r_local, (row, c_row)) in v_blk
                    .chunks_exact(ku)
                    .zip(c_blk.chunks_exact_mut(code_row))
                    .enumerate()
                {
                    let rt = r_local / 128;
                    let inner = r_local % 128;
                    let swiz_row = (inner % 32) * 16 + (inner / 32) * 4;
                    for g in 0..(ku / 16) {
                        let c0 = g * 16;
                        let g_max = row[c0..c0 + 16]
                            .iter()
                            .map(|v| v.abs())
                            .fold(0.0_f32, f32::max);
                        let raw_scale = if g_max == 0.0 {
                            0.0
                        } else {
                            g_max / (6.0 * coeff)
                        };
                        let s_byte = f32_abs_to_e4m3fn_u8(raw_scale);
                        let s_off = (rt * k_tiles + (g >> 2)) * 512 + swiz_row + (g & 3);
                        s_blk[s_off] = s_byte;
                        let s_val = (decode_e4m3fn_f64(s_byte).unwrap_or(0.0) as f32) * coeff;
                        if s_val == 0.0 {
                            continue;
                        }
                        let inv_s = 1.0_f32 / s_val;
                        for pair in 0..8 {
                            let lo = f32_to_e2m1_nibble(row[c0 + pair * 2] * inv_s);
                            let hi = f32_to_e2m1_nibble(row[c0 + pair * 2 + 1] * inv_s);
                            c_row[c0 / 2 + pair] = lo | (hi << 4);
                        }
                    }
                }
            });
        }
    });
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
