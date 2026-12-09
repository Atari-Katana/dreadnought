//! Independent CPU `f64` reference decoders for persistent rank-3 MoE expert
//! banks (`nvfp4_expert_rg16_v1`, `fp8_expert_b128_v1`, `mxfp8_expert_rg16_v1`).

use infernix_core::dtype::{bf16_bits_to_f32, decode_ue8m0_f64};
use infernix_core::weight::{QType, QuantLayout, weight_geometry};

use crate::codec_decode::{
    check_payload_len, decode_rg16_units_f64, read_positive_f32_le, validate_e4m3fn_code,
};
use crate::error::{ArtifactError, ArtifactResult};

const MAX_EXPONENT_SPREAD: i32 = 62;

/// Decoded rank-3 expert bank matrices in row-major `[experts, rows, cols]` order.
#[derive(Debug, Clone, PartialEq)]
pub struct ExpertBankDecoded {
    pub experts: usize,
    pub hidden: usize,
    pub intermediate: usize,
    /// `[experts, intermediate, hidden]`
    pub gate: Vec<f64>,
    /// `[experts, intermediate, hidden]`
    pub up: Vec<f64>,
    /// `[experts, hidden, intermediate]`
    pub down: Vec<f64>,
}

/// Decodes `nvfp4_expert_rg16_v1` (`nvfp4_mul` + `ExpertRg16`) to `f64`.
pub fn decode_nvfp4_expert_rg16_f64(
    experts: u64,
    hidden: u64,
    intermediate: u64,
    payload: &[u8],
) -> ArtifactResult<ExpertBankDecoded> {
    let geom = weight_geometry(
        QType::Nvfp4Mul,
        QuantLayout::ExpertRg16,
        &[experts, hidden, intermediate],
    )?;
    check_payload_len("nvfp4_expert_rg16", payload, &geom)?;
    let (e, h, i) = (experts as usize, hidden as usize, intermediate as usize);
    let stride = geom.record_stride as usize;
    let gu_units_bytes = ((2 * i) / 16) * (h / 16) * 144;
    let dn_units_bytes = (h / 16) * (i / 16) * 144;
    let mult_base = geom.scale_offset as usize;

    let mut gate = Vec::with_capacity(e * i * h);
    let mut up = Vec::with_capacity(e * i * h);
    let mut down = Vec::with_capacity(e * h * i);

    for ex in 0..e {
        let rec = &payload[ex * stride..];
        let mp = &payload[mult_base + ex * 12..];
        let mult_g = read_positive_f32_le(&mp[0..4], "gate weight_scale_2")?;
        let mult_u = read_positive_f32_le(&mp[4..8], "up weight_scale_2")?;
        let mult_d = read_positive_f32_le(&mp[8..12], "down weight_scale_2")?;

        // Decode gate_up raw units with unit multiplier, then apply separate gate/up multipliers.
        let gu = decode_rg16_units_f64(&rec[..gu_units_bytes], 2 * i, h, 1.0, "nvfp4_expert_gu")?;
        for row_idx in 0..i {
            let g_row = &gu[(2 * row_idx) * h..(2 * row_idx + 1) * h];
            let u_row = &gu[(2 * row_idx + 1) * h..(2 * row_idx + 2) * h];
            gate.extend(g_row.iter().map(|&v| v * mult_g));
            up.extend(u_row.iter().map(|&v| v * mult_u));
        }

        let dn = decode_rg16_units_f64(
            &rec[gu_units_bytes..gu_units_bytes + dn_units_bytes],
            h,
            i,
            mult_d,
            "nvfp4_expert_dn",
        )?;
        down.extend_from_slice(&dn);
    }

    Ok(ExpertBankDecoded {
        experts: e,
        hidden: h,
        intermediate: i,
        gate,
        up,
        down,
    })
}

fn validate_bf16_b128_scales(
    raw_words: &[u8],
    n: usize,
    k: usize,
    label: &str,
) -> ArtifactResult<Vec<f64>> {
    let nr = n / 128;
    let kc = k / 128;
    let mut scales = Vec::with_capacity(nr * kc);
    for r in 0..nr {
        let mut min_exp = i32::MAX;
        let mut max_exp = i32::MIN;
        for c in 0..kc {
            let off = (r * kc + c) * 2;
            let w = u16::from_le_bytes([raw_words[off], raw_words[off + 1]]);
            let exp = ((w >> 7) & 0xFF) as i32;
            if (w & 0x8000) != 0 || exp == 0 || exp == 0xFF {
                return Err(ArtifactError::InvalidArtifact(format!(
                    "{label}: scale word 0x{w:04X} must be positive normal finite BF16"
                )));
            }
            min_exp = min_exp.min(exp);
            max_exp = max_exp.max(exp);
            scales.push(f64::from(bf16_bits_to_f32(w)));
        }
        if max_exp - min_exp > MAX_EXPONENT_SPREAD {
            return Err(ArtifactError::InvalidArtifact(format!(
                "{label}: row block scale exponent spread {} exceeds {MAX_EXPONENT_SPREAD}",
                max_exp - min_exp
            )));
        }
    }
    Ok(scales)
}

fn dequant_b128_matrix(
    codes: &[u8],
    scale_words: &[u8],
    n: usize,
    k: usize,
    label: &str,
) -> ArtifactResult<Vec<f64>> {
    let scales = validate_bf16_b128_scales(scale_words, n, k, label)?;
    let kc = k / 128;
    let mut out = Vec::with_capacity(n * k);
    for r in 0..n {
        for c in 0..k {
            let code = validate_e4m3fn_code(codes[r * k + c], label)?;
            let scale = scales[(r / 128) * kc + (c / 128)];
            out.push(code * scale);
        }
    }
    Ok(out)
}

/// Decodes `fp8_expert_b128_v1` (`fp8_e4m3fn_b128` + `Fp8ExpertB128`) to `f64`.
pub fn decode_fp8_expert_b128_f64(
    experts: u64,
    hidden: u64,
    intermediate: u64,
    payload: &[u8],
) -> ArtifactResult<ExpertBankDecoded> {
    let geom = weight_geometry(
        QType::Fp8E4M3FnB128,
        QuantLayout::Fp8ExpertB128,
        &[experts, hidden, intermediate],
    )?;
    check_payload_len("fp8_expert_b128", payload, &geom)?;
    let (e, h, i) = (experts as usize, hidden as usize, intermediate as usize);
    let stride = geom.record_stride as usize;
    let ih = i * h;
    let scale_mat_bytes = (h / 128) * (i / 128) * 2;
    let scale_base = 3 * ih;

    let mut gate = Vec::with_capacity(e * ih);
    let mut up = Vec::with_capacity(e * ih);
    let mut down = Vec::with_capacity(e * ih);

    for ex in 0..e {
        let rec = &payload[ex * stride..];
        gate.extend(dequant_b128_matrix(
            &rec[0..ih],
            &rec[scale_base..scale_base + scale_mat_bytes],
            i,
            h,
            "fp8_b128_gate",
        )?);
        up.extend(dequant_b128_matrix(
            &rec[ih..2 * ih],
            &rec[scale_base + scale_mat_bytes..scale_base + 2 * scale_mat_bytes],
            i,
            h,
            "fp8_b128_up",
        )?);
        down.extend(dequant_b128_matrix(
            &rec[2 * ih..3 * ih],
            &rec[scale_base + 2 * scale_mat_bytes..scale_base + 3 * scale_mat_bytes],
            h,
            i,
            "fp8_b128_down",
        )?);
    }

    Ok(ExpertBankDecoded {
        experts: e,
        hidden: h,
        intermediate: i,
        gate,
        up,
        down,
    })
}

fn decode_mxfp8_units(
    units: &[u8],
    rows: usize,
    k: usize,
    label: &str,
) -> ArtifactResult<Vec<f64>> {
    let g_count = rows / 16;
    let b_count = k / 32;
    let mut out = vec![0.0f64; rows * k];
    for grp in 0..g_count {
        for blk in 0..b_count {
            let unit = &units[(grp * b_count + blk) * 528..][..528];
            let mut scales = [0.0f64; 16];
            for r_in in 0..16 {
                let s_word = unit[512 + r_in];
                if !(3..=246).contains(&s_word) {
                    return Err(ArtifactError::InvalidArtifact(format!(
                        "{label}: UE8M0 scale {s_word} outside [3, 246]"
                    )));
                }
                scales[r_in] = decode_ue8m0_f64(s_word).ok_or_else(|| {
                    ArtifactError::InvalidArtifact(format!("invalid UE8M0 word 0x{s_word:02X}"))
                })?;
            }
            for (r_in, &row_scale) in scales.iter().enumerate() {
                let half = r_in / 8;
                let g = r_in % 8;
                let row = grp * 16 + r_in;
                for k_in in 0..32 {
                    let k_half = k_in / 16;
                    let t = (k_in % 16) / 4;
                    let kk = k_in % 4;
                    let lane = 4 * g + t;
                    let code_byte = unit[lane * 16 + k_half * 8 + half * 4 + kk];
                    let val = validate_e4m3fn_code(code_byte, label)?;
                    out[row * k + blk * 32 + k_in] = val * row_scale;
                }
            }
        }
    }
    Ok(out)
}

/// Decodes `mxfp8_expert_rg16_v1` (`fp8_e4m3fn_g32_e8m0` + `Mxfp8ExpertRg16`) to `f64`.
pub fn decode_mxfp8_expert_rg16_f64(
    experts: u64,
    hidden: u64,
    intermediate: u64,
    payload: &[u8],
) -> ArtifactResult<ExpertBankDecoded> {
    let geom = weight_geometry(
        QType::Fp8E4M3FnG32E8M0,
        QuantLayout::Mxfp8ExpertRg16,
        &[experts, hidden, intermediate],
    )?;
    check_payload_len("mxfp8_expert_rg16", payload, &geom)?;
    let (e, h, i) = (experts as usize, hidden as usize, intermediate as usize);
    let stride = geom.record_stride as usize;
    let gu_bytes = ((2 * i) / 16) * (h / 32) * 528;
    let dn_bytes = (h / 16) * (i / 32) * 528;

    let mut gate = Vec::with_capacity(e * i * h);
    let mut up = Vec::with_capacity(e * i * h);
    let mut down = Vec::with_capacity(e * h * i);

    for ex in 0..e {
        let rec = &payload[ex * stride..];
        let gu = decode_mxfp8_units(&rec[..gu_bytes], 2 * i, h, "mxfp8_expert_gu")?;
        for row_idx in 0..i {
            gate.extend_from_slice(&gu[(2 * row_idx) * h..(2 * row_idx + 1) * h]);
            up.extend_from_slice(&gu[(2 * row_idx + 1) * h..(2 * row_idx + 2) * h]);
        }
        let dn = decode_mxfp8_units(&rec[gu_bytes..gu_bytes + dn_bytes], h, i, "mxfp8_expert_dn")?;
        down.extend_from_slice(&dn);
    }

    Ok(ExpertBankDecoded {
        experts: e,
        hidden: h,
        intermediate: i,
        gate,
        up,
        down,
    })
}
