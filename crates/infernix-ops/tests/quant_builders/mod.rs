//! Quantized matrix payload generators and independent FP64 CPU decoders for tests.

use half::{bf16, f16};
use infernix_core::dtype::{decode_e2m1_f64, decode_e4m3fn_f64, decode_ue8m0_f64};
use infernix_core::weight::{
    QType, QuantLayout, WeightGeometry, weight_geometry, weight_scale_offset,
};

pub fn build_row_split(
    qtype: QType,
    n: usize,
    k: usize,
    seed: usize,
) -> (WeightGeometry, Vec<u8>, Vec<f64>) {
    let geom = weight_geometry(qtype, QuantLayout::RowSplit, &[n as u64, k as u64]).unwrap();
    let mut raw = vec![0u8; geom.bytes as usize];
    let gs = geom.group_size as usize;
    let code_row = geom.code_bytes_per_row as usize;
    let scale_off = geom.scale_offset as usize;
    let scale_row = geom.scale_bytes_per_row as usize;
    let mut f64s = vec![0.0f64; n * k];

    for r in 0..n {
        for g in 0..(k / gs) {
            let s_val = f16::from_f32(0.03125 * (((r + g + seed) % 5 + 1) as f32));
            let sb = s_val.to_bits().to_le_bytes();
            let sp = scale_off + r * scale_row + g * 2;
            raw[sp..sp + 2].copy_from_slice(&sb);
        }
        for c in 0..k {
            let g = c / gs;
            let elem = c % gs;
            let sp = scale_off + r * scale_row + g * 2;
            let scale = f64::from(f16::from_le_bytes([raw[sp], raw[sp + 1]]).to_f32());
            let code: i32 = match qtype {
                QType::Q8G32Fp16 => {
                    let v = (((r * 7 + c * 3 + seed) % 25) as i32) - 12;
                    raw[r * code_row + c] = (v as i8) as u8;
                    v
                }
                QType::Q4G64Fp16 => {
                    let v = (((r * 5 + c * 3 + seed) % 15) as i32) - 7;
                    let u = (v & 0x0F) as u8;
                    let p = r * code_row + g * 32 + elem / 2;
                    if elem.is_multiple_of(2) {
                        raw[p] = (raw[p] & 0xF0) | u;
                    } else {
                        raw[p] = (raw[p] & 0x0F) | (u << 4);
                    }
                    v
                }
                _ => unreachable!(),
            };
            f64s[r * k + c] = f64::from(code) * scale;
        }
    }
    (geom, raw, f64s)
}

pub fn build_fp8_row(
    qtype: QType,
    n: usize,
    k: usize,
    seed: usize,
) -> (WeightGeometry, Vec<u8>, Vec<f64>) {
    let geom = weight_geometry(qtype, QuantLayout::RowScale, &[n as u64, k as u64]).unwrap();
    let mut raw = vec![0u8; geom.bytes as usize];
    let scale_off = geom.scale_offset as usize;
    let is_f32 = qtype == QType::Fp8E4M3FnRowF32;
    let valid_codes: [u8; 8] = [0x38, 0x3C, 0x40, 0xB8, 0xBC, 0xC0, 0x34, 0x00];
    let mut f64s = vec![0.0f64; n * k];
    for r in 0..n {
        let s_f64 = if is_f32 {
            let s = 0.25 + ((r + seed) % 5) as f32 * 0.125;
            raw[scale_off + r * 4..scale_off + r * 4 + 4].copy_from_slice(&s.to_le_bytes());
            f64::from(s)
        } else {
            let s = bf16::from_f32(0.25 + ((r + seed) % 5) as f32 * 0.125);
            raw[scale_off + r * 2..scale_off + r * 2 + 2]
                .copy_from_slice(&s.to_bits().to_le_bytes());
            f64::from(s.to_f32())
        };
        for c in 0..k {
            let code = valid_codes[(r * 11 + c * 5 + seed) % valid_codes.len()];
            raw[r * k + c] = code;
            f64s[r * k + c] = decode_e4m3fn_f64(code).unwrap() * s_f64;
        }
    }
    (geom, raw, f64s)
}

pub fn build_fp8_g32(n: usize, k: usize, seed: usize) -> (WeightGeometry, Vec<u8>, Vec<f64>) {
    let geom = weight_geometry(
        QType::Fp8E4M3FnG32E8M0,
        QuantLayout::G32ScaleRows16,
        &[n as u64, k as u64],
    )
    .unwrap();
    let mut raw = vec![0u8; geom.bytes as usize];
    let scale_off = geom.scale_offset as usize;
    let groups = k / 32;
    let valid_codes: [u8; 6] = [0x38, 0x3C, 0xB8, 0xBC, 0x30, 0x00];
    let mut f64s = vec![0.0f64; n * k];
    for r in 0..n {
        for g in 0..groups {
            let e = (124 + ((r + g + seed) % 5)) as u8;
            let idx = (r / 16) * groups * 16 + (r % 16) + g * 16;
            raw[scale_off + idx] = e;
        }
        for c in 0..k {
            let g = c / 32;
            let code = valid_codes[(r * 7 + c + seed) % valid_codes.len()];
            raw[r * k + c] = code;
            let idx = (r / 16) * groups * 16 + (r % 16) + g * 16;
            let sc = decode_ue8m0_f64(raw[scale_off + idx]).unwrap();
            f64s[r * k + c] = decode_e4m3fn_f64(code).unwrap() * sc;
        }
    }
    (geom, raw, f64s)
}

pub fn build_nvfp4_block(
    qtype: QType,
    n: usize,
    k: usize,
    seed: usize,
) -> (WeightGeometry, Vec<u8>, Vec<f64>) {
    let geom = weight_geometry(
        qtype,
        QuantLayout::BlockScaleK16M128x4,
        &[n as u64, k as u64],
    )
    .unwrap();
    let mut raw = vec![0u8; geom.bytes as usize];
    let coeff = 1.25f32;
    raw[geom.divisor_offset as usize..geom.divisor_offset as usize + 4]
        .copy_from_slice(&coeff.to_le_bytes());
    let scales_e4m3: [u8; 4] = [0x38, 0x3C, 0x40, 0x34];
    let mut f64s = vec![0.0f64; n * k];
    for r in 0..n {
        for g in 0..(k / 16) {
            let off = weight_scale_offset(&geom, r as u64, g as u64).unwrap() as usize;
            raw[off] = scales_e4m3[(r + g + seed) % scales_e4m3.len()];
        }
        for c in 0..k {
            let nib = ((r * 3 + c * 5 + seed) % 16) as u8;
            let bp = r * (k / 2) + c / 2;
            if c.is_multiple_of(2) {
                raw[bp] = (raw[bp] & 0xF0) | nib;
            } else {
                raw[bp] = (raw[bp] & 0x0F) | (nib << 4);
            }
            let soff = weight_scale_offset(&geom, r as u64, (c / 16) as u64).unwrap() as usize;
            let v = decode_e2m1_f64(nib) * decode_e4m3fn_f64(raw[soff]).unwrap();
            f64s[r * k + c] = if qtype == QType::Nvfp4Mul {
                v * f64::from(coeff)
            } else {
                v / f64::from(coeff)
            };
        }
    }
    (geom, raw, f64s)
}
