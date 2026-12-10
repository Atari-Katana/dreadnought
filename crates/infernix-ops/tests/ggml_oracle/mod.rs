//! Independent CPU `f64` reference decoder for all 13 GGML block layouts.

use half::f16;
use infernix_core::ggml::{ggml_block_bytes, ggml_block_elems};
use infernix_core::weight::QType;

fn parse_c_array_u64(src: &str, name: &str) -> Vec<u64> {
    let start = src.find(name).unwrap();
    let brace = src[start..].find('{').unwrap() + start + 1;
    let end = src[brace..].find('}').unwrap() + brace;
    src[brace..end]
        .split(',')
        .filter_map(|tok| {
            let s = tok.trim().trim_end_matches("ULL").trim_end_matches('U');
            if s.is_empty() {
                None
            } else if let Some(hex) = s.strip_prefix("0x") {
                Some(u64::from_str_radix(hex, 16).unwrap())
            } else {
                Some(s.parse::<i64>().unwrap() as u64)
            }
        })
        .collect()
}

pub fn cpu_decode_ggml_row(format: QType, row: &[u8], k: usize) -> Vec<f64> {
    let ta = include_str!("../../kernels/ggml_tables_a.cuh");
    let tb = include_str!("../../kernels/ggml_tables_b.cuh");
    let ksigns = parse_c_array_u64(ta, "k_ksigns_iq2xs");
    let iq4nl: [i32; 16] = [
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
    ];
    let iq2xxs = parse_c_array_u64(ta, "k_iq2xxs_grid");
    let iq2xs = parse_c_array_u64(ta, "k_iq2xs_grid");
    let iq2s = parse_c_array_u64(tb, "k_iq2s_grid");
    let iq3xxs = parse_c_array_u64(tb, "k_iq3xxs_grid");
    let iq3s = parse_c_array_u64(tb, "k_iq3s_grid");

    let be = ggml_block_elems(format) as usize;
    let bb = ggml_block_bytes(format) as usize;
    let parts = be / 8;
    let kappa = match format {
        QType::GgmlIq2S | QType::GgmlIq2Xxs | QType::GgmlIq2Xs => 0.125f64,
        QType::GgmlIq3Xxs => 0.25f64,
        _ => 1.0f64,
    };
    let mut out = vec![0.0f64; k];
    for blk in 0..(k / be) {
        let b = &row[blk * bb..(blk + 1) * bb];
        for part in 0..parts {
            let mut sub = 1i32;
            let mut min_sub = 0i32;
            let mut d_bits = u16::from_le_bytes([b[0], b[1]]);
            let mut dmin_bits = 0u16;
            let mut code = [0i32; 8];
            match format {
                QType::GgmlQ2_0 => {
                    let (q0, q1) = (b[2 + 2 * part], b[3 + 2 * part]);
                    for j in 0..4 {
                        code[j] = i32::from((q0 >> (2 * j)) & 3) - 1;
                        code[j + 4] = i32::from((q1 >> (2 * j)) & 3) - 1;
                    }
                }
                QType::GgmlQ8_0 => {
                    for (j, slot) in code.iter_mut().enumerate() {
                        *slot = i32::from(b[2 + 8 * part + j] as i8);
                    }
                }
                QType::GgmlIq4Nl => {
                    let qs = &b[2 + 8 * (part & 1)..];
                    let sh = if part >= 2 { 4 } else { 0 };
                    for (j, slot) in code.iter_mut().enumerate() {
                        *slot = iq4nl[((qs[j] >> sh) & 0xF) as usize];
                    }
                }
                QType::GgmlQ5_0 => {
                    let qh = u32::from_le_bytes([b[2], b[3], b[4], b[5]]);
                    let qs = &b[6 + 8 * (part & 1)..];
                    let sh = if part >= 2 { 4 } else { 0 };
                    for (j, slot) in code.iter_mut().enumerate() {
                        let q = ((qs[j] >> sh) & 0xF) as u32 | (((qh >> (8 * part + j)) & 1) << 4);
                        *slot = q as i32 - 16;
                    }
                }
                QType::GgmlIq4Xs => {
                    let (ib, p) = (part / 4, part % 4);
                    let sh = u16::from_le_bytes([b[2], b[3]]);
                    let ls = ((b[4 + ib / 2] >> (4 * (ib % 2))) & 0xF) as i32
                        | (((sh >> (2 * ib)) & 3) as i32) << 4;
                    sub = ls - 32;
                    let qs = &b[8 + 16 * ib + 8 * (p & 1)..];
                    let shift = if p >= 2 { 4 } else { 0 };
                    for (j, slot) in code.iter_mut().enumerate() {
                        *slot = iq4nl[((qs[j] >> shift) & 0xF) as usize];
                    }
                }
                QType::GgmlQ4K | QType::GgmlQ5K => {
                    dmin_bits = u16::from_le_bytes([b[2], b[3]]);
                    let e = 8 * part;
                    let (ch, l) = (e / 64, e % 64);
                    let (sb, li) = (2 * ch + usize::from(l >= 32), l % 32);
                    let q = &b[4..];
                    if sb < 4 {
                        sub = i32::from(q[sb] & 63);
                        min_sub = i32::from(q[sb + 4] & 63);
                    } else {
                        sub = i32::from((q[sb + 4] & 0xF) | ((q[sb - 4] >> 6) << 4));
                        min_sub = i32::from((q[sb + 4] >> 4) | ((q[sb] >> 6) << 4));
                    }
                    let base_q = if format == QType::GgmlQ4K { 16 } else { 48 };
                    let qs = &b[base_q + 32 * ch + li..];
                    let sh = if l >= 32 { 4 } else { 0 };
                    for (j, slot) in code.iter_mut().enumerate() {
                        let mut v = i32::from((qs[j] >> sh) & 0xF);
                        if format == QType::GgmlQ5K {
                            v += i32::from((b[16 + li + j] >> sb) & 1) << 4;
                        }
                        *slot = v;
                    }
                }
                QType::GgmlQ6K => {
                    d_bits = u16::from_le_bytes([b[208], b[209]]);
                    let e = 8 * part;
                    let (half, r) = (e / 128, e % 128);
                    let (quarter, l) = (r / 32, r % 32);
                    let ql = &b[64 * half + (quarter & 1) * 32 + l..];
                    let qh = &b[128 + 32 * half + l..];
                    let (lsh, hsh) = (if quarter >= 2 { 4 } else { 0 }, 2 * quarter);
                    sub = i32::from(b[192 + 8 * half + l / 16 + 2 * quarter] as i8);
                    for (j, slot) in code.iter_mut().enumerate() {
                        *slot =
                            i32::from(((ql[j] >> lsh) & 0xF) | (((qh[j] >> hsh) & 3) << 4)) - 32;
                    }
                }
                QType::GgmlIq2S => {
                    let (ib, l) = (part / 4, part % 4);
                    let idx = b[2 + 4 * ib + l] as usize
                        | (((b[66 + ib] as usize) << (8 - 2 * l)) & 0x300);
                    let g = iq2s[idx];
                    let signs = b[34 + 4 * ib + l];
                    for (j, slot) in code.iter_mut().enumerate() {
                        let c = ((g >> (8 * j)) & 0xFF) as i32;
                        *slot = if (signs >> j) & 1 != 0 { -c } else { c };
                    }
                    sub = 2 * i32::from((b[74 + ib] >> (4 * (l / 2))) & 0xF) + 1;
                }
                QType::GgmlIq2Xxs => {
                    let (ib, l) = (part / 4, part % 4);
                    let aux = u32::from_le_bytes([
                        b[6 + 8 * ib],
                        b[7 + 8 * ib],
                        b[8 + 8 * ib],
                        b[9 + 8 * ib],
                    ]);
                    let g = iq2xxs[b[2 + 8 * ib + l] as usize];
                    let signs = ksigns[((aux >> (7 * l)) & 127) as usize] as u8;
                    for (j, slot) in code.iter_mut().enumerate() {
                        let c = ((g >> (8 * j)) & 0xFF) as i32;
                        *slot = if (signs >> j) & 1 != 0 { -c } else { c };
                    }
                    sub = 2 * (aux >> 28) as i32 + 1;
                }
                QType::GgmlIq2Xs => {
                    let (ib, l) = (part / 4, part % 4);
                    let q = u16::from_le_bytes([b[2 + 8 * ib + 2 * l], b[3 + 8 * ib + 2 * l]]);
                    let g = iq2xs[(q & 511) as usize];
                    let signs = ksigns[(q >> 9) as usize] as u8;
                    for (j, slot) in code.iter_mut().enumerate() {
                        let c = ((g >> (8 * j)) & 0xFF) as i32;
                        *slot = if (signs >> j) & 1 != 0 { -c } else { c };
                    }
                    sub = 2 * i32::from((b[66 + ib] >> (4 * (l / 2))) & 0xF) + 1;
                }
                QType::GgmlIq3Xxs => {
                    let (ib, l) = (part / 4, part % 4);
                    let aux = u32::from_le_bytes([
                        b[66 + 4 * ib],
                        b[67 + 4 * ib],
                        b[68 + 4 * ib],
                        b[69 + 4 * ib],
                    ]);
                    let g1 = iq3xxs[b[2 + 8 * ib + 2 * l] as usize];
                    let g2 = iq3xxs[b[2 + 8 * ib + 2 * l + 1] as usize];
                    let signs = ksigns[((aux >> (7 * l)) & 127) as usize] as u8;
                    for j in 0..4 {
                        code[j] = ((g1 >> (8 * j)) & 0xFF) as i32;
                        code[j + 4] = ((g2 >> (8 * j)) & 0xFF) as i32;
                    }
                    for (j, slot) in code.iter_mut().enumerate() {
                        if (signs >> j) & 1 != 0 {
                            *slot = -*slot;
                        }
                    }
                    sub = 2 * (aux >> 28) as i32 + 1;
                }
                QType::GgmlIq3S => {
                    let (sb, l) = (part / 4, part % 4);
                    let qh = b[66 + sb] as usize;
                    let i1 = b[2 + 8 * sb + 2 * l] as usize | ((qh << (8 - 2 * l)) & 256);
                    let i2 = b[2 + 8 * sb + 2 * l + 1] as usize | ((qh << (7 - 2 * l)) & 256);
                    let g1 = iq3s[i1];
                    let g2 = iq3s[i2];
                    let signs = b[74 + 4 * sb + l];
                    for j in 0..4 {
                        code[j] = ((g1 >> (8 * j)) & 0xFF) as i32;
                        code[j + 4] = ((g2 >> (8 * j)) & 0xFF) as i32;
                    }
                    for (j, slot) in code.iter_mut().enumerate() {
                        if (signs >> j) & 1 != 0 {
                            *slot = -*slot;
                        }
                    }
                    sub = 2 * i32::from((b[106 + sb / 2] >> (4 * (sb % 2))) & 0xF) + 1;
                }
                _ => unreachable!(),
            }
            let d = f64::from(f16::from_bits(d_bits).to_f32());
            let dmin = f64::from(f16::from_bits(dmin_bits).to_f32());
            for (j, &cval) in code.iter().enumerate() {
                out[blk * be + 8 * part + j] =
                    (d * f64::from(sub * cval) - dmin * f64::from(min_sub)) * kappa;
            }
        }
    }
    out
}

pub fn make_ggml_payload(format: QType, n: usize, k: usize, seed: usize) -> (Vec<u8>, Vec<f64>) {
    let be = ggml_block_elems(format) as usize;
    let bb = ggml_block_bytes(format) as usize;
    let bpr = k / be;
    let mut raw = vec![0u8; n * bpr * bb];
    let scale_f16 = f16::from_f32(0.0625).to_bits().to_le_bytes();
    for r in 0..n {
        for blk in 0..bpr {
            let b = &mut raw[(r * bpr + blk) * bb..][..bb];
            for (idx, byte) in b.iter_mut().enumerate() {
                *byte = ((r * 31 + blk * 17 + idx * 13 + seed) & 0xFF) as u8;
            }
            if format == QType::GgmlQ6K {
                b[208..210].copy_from_slice(&scale_f16);
            } else {
                b[0..2].copy_from_slice(&scale_f16);
                if format == QType::GgmlQ4K || format == QType::GgmlQ5K {
                    b[2..4].copy_from_slice(&f16::from_f32(0.03125).to_bits().to_le_bytes());
                }
            }
        }
    }
    let mut f64s = Vec::with_capacity(n * k);
    for r in 0..n {
        f64s.extend(cpu_decode_ggml_row(
            format,
            &raw[r * bpr * bb..(r + 1) * bpr * bb],
            k,
        ));
    }
    (raw, f64s)
}

pub fn make_ggml_tiles16_payload(format: QType, n: usize, k: usize, rows_raw: &[u8]) -> Vec<u8> {
    let bb = ggml_block_bytes(format) as usize;
    let bpr = k / 256;
    let tiles = n.div_ceil(16);
    let mut out = vec![0u8; tiles * 16 * bpr * bb];
    for r in 0..n {
        let tile = r / 16;
        let r_in = r % 16;
        for b in 0..bpr {
            let src = &rows_raw[(r * bpr + b) * bb..][..bb];
            let dst_off = ((tile * bpr + b) * 16 + r_in) * bb;
            out[dst_off..dst_off + bb].copy_from_slice(src);
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
pub fn verify_ggml_linear_and_embed(
    fmt: QType,
    got_y_bits: &[u32],
    oracle_y: &[f64],
    got_emb_bits: &[u16],
    w_f64: &[f64],
    ids: &[i32],
    m: usize,
    n: usize,
    k: usize,
) -> f64 {
    let mut max_rel = 0.0f64;
    for i in 0..m * n {
        let got = f64::from(f32::from_bits(got_y_bits[i]));
        let rel = (got - oracle_y[i]).abs() / oracle_y[i].abs().max(1.0);
        max_rel = max_rel.max(rel);
        assert!(
            rel <= 1e-5,
            "GGML {fmt:?} linear mismatch: got={got} oracle={}",
            oracle_y[i]
        );
    }
    for (tok, &id) in ids.iter().enumerate() {
        for c in 0..k {
            let got = f64::from(half::bf16::from_bits(got_emb_bits[tok * k + c]).to_f32());
            let expected = if id >= 0 && (id as usize) < n {
                f64::from(half::bf16::from_f32(w_f64[id as usize * k + c] as f32).to_f32())
            } else {
                0.0
            };
            assert_eq!(got, expected, "GGML {fmt:?} embed mismatch tok={tok} c={c}");
        }
    }
    max_rel
}
