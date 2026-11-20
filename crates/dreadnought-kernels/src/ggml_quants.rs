//! Bit-exact Rust implementations of GGML K-quant and IQ-quant dequantization
//! (`Q2_K`, `Q3_K`, `Q5_K`, `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`,
//! `IQ3_XXS`, `IQ3_S`, `IQ4_XS`), matching `ggml-quants.c` verbatim.

use crate::error::{KernelError, KernelResult};
use crate::iq_tables::{
    IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID, KMASK_IQ2XS,
    KSIGNS_IQ2XS, KVALUES_IQ4NL,
};
use crate::weights::{dequantize_q4_k_to_f32, dequantize_q6_k_to_f32, dequantize_q8_0_to_f32};
use dreadnought_core::DType;
use half::{bf16, f16};

const QK_K: usize = 256;
const IQ1S_DELTA: f32 = 0.125;

#[inline(always)]
fn read_f16_le(bytes: &[u8]) -> f32 {
    f16::from_le_bytes([bytes[0], bytes[1]]).to_f32()
}

#[inline(always)]
fn read_u16_le(bytes: &[u8]) -> u16 {
    u16::from_le_bytes([bytes[0], bytes[1]])
}

#[inline(always)]
fn read_u32_le(bytes: &[u8]) -> u32 {
    u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

#[inline(always)]
fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

/// Dequantizes `Q2_K` (84 bytes / 256 elems: scales[16], qs[64], d: f16, dmin: f16).
pub fn dequantize_q2_k_to_f32(src: &[u8], dst: &mut [f32]) -> KernelResult<()> {
    if !dst.len().is_multiple_of(QK_K) || src.len() != (dst.len() / QK_K) * 84 {
        return Err(KernelError::InvalidDimension("Q2_K buffer length mismatch"));
    }
    for (blk, out_blk) in src.chunks_exact(84).zip(dst.chunks_exact_mut(QK_K)) {
        let scales = &blk[0..16];
        let qs = &blk[16..80];
        let d = read_f16_le(&blk[80..82]);
        let min = read_f16_le(&blk[82..84]);

        let mut is = 0usize;
        let mut out_idx = 0usize;
        for chunk in 0..2 {
            let q = &qs[chunk * 32..(chunk + 1) * 32];
            let mut shift = 0u32;
            for _j in 0..4 {
                let sc = scales[is];
                is += 1;
                let dl = d * (sc & 0x0F) as f32;
                let ml = min * (sc >> 4) as f32;
                for &qv in &q[..16] {
                    out_blk[out_idx] = dl * ((qv >> shift) & 3) as f32 - ml;
                    out_idx += 1;
                }

                let sc = scales[is];
                is += 1;
                let dl = d * (sc & 0x0F) as f32;
                let ml = min * (sc >> 4) as f32;
                for &qv in &q[16..32] {
                    out_blk[out_idx] = dl * ((qv >> shift) & 3) as f32 - ml;
                    out_idx += 1;
                }

                shift += 2;
            }
        }
    }
    Ok(())
}

/// Dequantizes `Q3_K` (110 bytes / 256 elems: hmask[32], qs[64], scales[12], d: f16).
pub fn dequantize_q3_k_to_f32(src: &[u8], dst: &mut [f32]) -> KernelResult<()> {
    if !dst.len().is_multiple_of(QK_K) || src.len() != (dst.len() / QK_K) * 110 {
        return Err(KernelError::InvalidDimension("Q3_K buffer length mismatch"));
    }
    const KMASK1: u32 = 0x0303_0303;
    const KMASK2: u32 = 0x0F0F_0F0F;

    for (blk, out_blk) in src.chunks_exact(110).zip(dst.chunks_exact_mut(QK_K)) {
        let hm = &blk[0..32];
        let qs = &blk[32..96];
        let raw_scales = &blk[96..108];
        let d_all = read_f16_le(&blk[108..110]);

        let a0 = read_u32_le(&raw_scales[0..4]);
        let a1 = read_u32_le(&raw_scales[4..8]);
        let tmp = read_u32_le(&raw_scales[8..12]);
        let aux = [
            (a0 & KMASK2) | ((tmp & KMASK1) << 4),
            (a1 & KMASK2) | (((tmp >> 2) & KMASK1) << 4),
            ((a0 >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4),
            ((a1 >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4),
        ];
        let mut scales = [0i8; 16];
        for (i, w) in aux.iter().enumerate() {
            let b = w.to_le_bytes();
            for j in 0..4 {
                scales[i * 4 + j] = b[j] as i8;
            }
        }

        let mut is = 0usize;
        let mut out_idx = 0usize;
        let mut m = 1u8;
        for chunk in 0..2 {
            let q = &qs[chunk * 32..(chunk + 1) * 32];
            let mut shift = 0u32;
            for _j in 0..4 {
                let dl = d_all * (scales[is] as i32 - 32) as f32;
                is += 1;
                for l in 0..16 {
                    let v = ((q[l] >> shift) & 3) as i32 - if (hm[l] & m) != 0 { 0 } else { 4 };
                    out_blk[out_idx] = dl * v as f32;
                    out_idx += 1;
                }

                let dl = d_all * (scales[is] as i32 - 32) as f32;
                is += 1;
                for l in 0..16 {
                    let v = ((q[l + 16] >> shift) & 3) as i32
                        - if (hm[l + 16] & m) != 0 { 0 } else { 4 };
                    out_blk[out_idx] = dl * v as f32;
                    out_idx += 1;
                }

                shift += 2;
                m = m.wrapping_shl(1);
            }
        }
    }
    Ok(())
}

/// Dequantizes `Q5_K` (176 bytes / 256 elems: d: f16, dmin: f16, scales[12], qh[32], qs[128]).
pub fn dequantize_q5_k_to_f32(src: &[u8], dst: &mut [f32]) -> KernelResult<()> {
    if !dst.len().is_multiple_of(QK_K) || src.len() != (dst.len() / QK_K) * 176 {
        return Err(KernelError::InvalidDimension("Q5_K buffer length mismatch"));
    }
    for (blk, out_blk) in src.chunks_exact(176).zip(dst.chunks_exact_mut(QK_K)) {
        let d = read_f16_le(&blk[0..2]);
        let min = read_f16_le(&blk[2..4]);
        let scales = &blk[4..16];
        let qh = &blk[16..48];
        let qs = &blk[48..176];

        let mut is = 0usize;
        let mut out_idx = 0usize;
        let mut u1 = 1u8;
        let mut u2 = 2u8;
        for chunk in 0..4 {
            let ql = &qs[chunk * 32..(chunk + 1) * 32];
            let (sc1, m1_u) = get_scale_min_k4(is, scales);
            let (sc2, m2_u) = get_scale_min_k4(is + 1, scales);
            let d1 = d * sc1 as f32;
            let m1 = min * m1_u as f32;
            let d2 = d * sc2 as f32;
            let m2 = min * m2_u as f32;
            for l in 0..32 {
                let q = (ql[l] & 0x0F) + if (qh[l] & u1) != 0 { 16 } else { 0 };
                out_blk[out_idx] = d1 * q as f32 - m1;
                out_idx += 1;
            }
            for l in 0..32 {
                let q = (ql[l] >> 4) + if (qh[l] & u2) != 0 { 16 } else { 0 };
                out_blk[out_idx] = d2 * q as f32 - m2;
                out_idx += 1;
            }
            is += 2;
            u1 = u1.wrapping_shl(2);
            u2 = u2.wrapping_shl(2);
        }
    }
    Ok(())
}

/// Dequantizes `IQ2_XXS` (66 bytes / 256 elems: d: f16, qs: [u16; 32]).
pub fn dequantize_iq2_xxs_to_f32(src: &[u8], dst: &mut [f32]) -> KernelResult<()> {
    if !dst.len().is_multiple_of(QK_K) || src.len() != (dst.len() / QK_K) * 66 {
        return Err(KernelError::InvalidDimension(
            "IQ2_XXS buffer length mismatch",
        ));
    }
    for (blk, out_blk) in src.chunks_exact(66).zip(dst.chunks_exact_mut(QK_K)) {
        let d = read_f16_le(&blk[0..2]);
        let qs_bytes = &blk[2..66];
        let mut out_idx = 0usize;
        for ib32 in 0..8 {
            let base = ib32 * 8;
            let aux0 = &qs_bytes[base..base + 4];
            let aux1 = read_u32_le(&qs_bytes[base + 4..base + 8]);
            let db = d * (0.5 + (aux1 >> 28) as f32) * 0.25;
            for l in 0..4 {
                let grid = IQ2XXS_GRID[aux0[l] as usize].to_le_bytes();
                let signs = KSIGNS_IQ2XS[((aux1 >> (7 * l)) & 127) as usize];
                for j in 0..8 {
                    let s = if (signs & KMASK_IQ2XS[j]) != 0 {
                        -1.0f32
                    } else {
                        1.0f32
                    };
                    out_blk[out_idx] = db * (grid[j] as f32) * s;
                    out_idx += 1;
                }
            }
        }
    }
    Ok(())
}

/// Dequantizes `IQ2_XS` (74 bytes / 256 elems: d: f16, qs: [u16; 32], scales[8]).
pub fn dequantize_iq2_xs_to_f32(src: &[u8], dst: &mut [f32]) -> KernelResult<()> {
    if !dst.len().is_multiple_of(QK_K) || src.len() != (dst.len() / QK_K) * 74 {
        return Err(KernelError::InvalidDimension(
            "IQ2_XS buffer length mismatch",
        ));
    }
    for (blk, out_blk) in src.chunks_exact(74).zip(dst.chunks_exact_mut(QK_K)) {
        let d = read_f16_le(&blk[0..2]);
        let qs_bytes = &blk[2..66];
        let scales = &blk[66..74];
        let mut out_idx = 0usize;
        for (ib32, &sc_byte) in scales.iter().enumerate() {
            let db = [
                d * (0.5 + (sc_byte & 0x0F) as f32) * 0.25,
                d * (0.5 + (sc_byte >> 4) as f32) * 0.25,
            ];
            for l in 0..4 {
                let off = (4 * ib32 + l) * 2;
                let q = read_u16_le(&qs_bytes[off..off + 2]);
                let grid = IQ2XS_GRID[(q & 511) as usize].to_le_bytes();
                let signs = KSIGNS_IQ2XS[(q >> 9) as usize];
                let dl = db[l / 2];
                for j in 0..8 {
                    let s = if (signs & KMASK_IQ2XS[j]) != 0 {
                        -1.0f32
                    } else {
                        1.0f32
                    };
                    out_blk[out_idx] = dl * (grid[j] as f32) * s;
                    out_idx += 1;
                }
            }
        }
    }
    Ok(())
}

/// Dequantizes `IQ2_S` (82 bytes / 256 elems: d: f16, qs[64], qh[8], scales[8]).
pub fn dequantize_iq2_s_to_f32(src: &[u8], dst: &mut [f32]) -> KernelResult<()> {
    if !dst.len().is_multiple_of(QK_K) || src.len() != (dst.len() / QK_K) * 82 {
        return Err(KernelError::InvalidDimension(
            "IQ2_S buffer length mismatch",
        ));
    }
    for (blk, out_blk) in src.chunks_exact(82).zip(dst.chunks_exact_mut(QK_K)) {
        let d = read_f16_le(&blk[0..2]);
        let qs_all = &blk[2..66];
        let qh = &blk[66..74];
        let scales = &blk[74..82];
        let mut out_idx = 0usize;
        for (ib32, &sc_byte) in scales.iter().enumerate() {
            let db = [
                d * (0.5 + (sc_byte & 0x0F) as f32) * 0.25,
                d * (0.5 + (sc_byte >> 4) as f32) * 0.25,
            ];
            let qs = &qs_all[ib32 * 4..(ib32 + 1) * 4];
            let signs = &qs_all[32 + ib32 * 4..32 + (ib32 + 1) * 4];
            for l in 0..4 {
                let dl = db[l / 2];
                let idx = (qs[l] as usize) | (((qh[ib32] as usize) << (8 - 2 * l)) & 0x300);
                let grid = IQ2S_GRID[idx].to_le_bytes();
                for j in 0..8 {
                    let s = if (signs[l] & KMASK_IQ2XS[j]) != 0 {
                        -1.0f32
                    } else {
                        1.0f32
                    };
                    out_blk[out_idx] = dl * (grid[j] as f32) * s;
                    out_idx += 1;
                }
            }
        }
    }
    Ok(())
}

/// Dequantizes `IQ3_XXS` (98 bytes / 256 elems: d: f16, qs[96] = 64B grid indices + 32B scales/signs).
pub fn dequantize_iq3_xxs_to_f32(src: &[u8], dst: &mut [f32]) -> KernelResult<()> {
    if !dst.len().is_multiple_of(QK_K) || src.len() != (dst.len() / QK_K) * 98 {
        return Err(KernelError::InvalidDimension(
            "IQ3_XXS buffer length mismatch",
        ));
    }
    for (blk, out_blk) in src.chunks_exact(98).zip(dst.chunks_exact_mut(QK_K)) {
        let d = read_f16_le(&blk[0..2]);
        let qs_all = &blk[2..66];
        let scales_and_signs = &blk[66..98];
        let mut out_idx = 0usize;
        for ib32 in 0..8 {
            let aux32 = read_u32_le(&scales_and_signs[ib32 * 4..(ib32 + 1) * 4]);
            let db = d * (0.5 + (aux32 >> 28) as f32) * 0.5;
            let qs = &qs_all[ib32 * 8..(ib32 + 1) * 8];
            for l in 0..4 {
                let signs = KSIGNS_IQ2XS[((aux32 >> (7 * l)) & 127) as usize];
                let g1 = IQ3XXS_GRID[qs[2 * l] as usize].to_le_bytes();
                let g2 = IQ3XXS_GRID[qs[2 * l + 1] as usize].to_le_bytes();
                for j in 0..4 {
                    let s1 = if (signs & KMASK_IQ2XS[j]) != 0 {
                        -1.0f32
                    } else {
                        1.0f32
                    };
                    let s2 = if (signs & KMASK_IQ2XS[j + 4]) != 0 {
                        -1.0f32
                    } else {
                        1.0f32
                    };
                    out_blk[out_idx + j] = db * (g1[j] as f32) * s1;
                    out_blk[out_idx + j + 4] = db * (g2[j] as f32) * s2;
                }
                out_idx += 8;
            }
        }
    }
    Ok(())
}

/// Dequantizes `IQ3_S` (110 bytes / 256 elems: d: f16, qs[64], qh[8], signs[32], scales[4]).
pub fn dequantize_iq3_s_to_f32(src: &[u8], dst: &mut [f32]) -> KernelResult<()> {
    if !dst.len().is_multiple_of(QK_K) || src.len() != (dst.len() / QK_K) * 110 {
        return Err(KernelError::InvalidDimension(
            "IQ3_S buffer length mismatch",
        ));
    }
    for (blk, out_blk) in src.chunks_exact(110).zip(dst.chunks_exact_mut(QK_K)) {
        let d = read_f16_le(&blk[0..2]);
        let qs_all = &blk[2..66];
        let qh_all = &blk[66..74];
        let signs_all = &blk[74..106];
        let scales = &blk[106..110];
        let mut out_idx = 0usize;
        for pair in 0..4 {
            let db1 = d * (1 + 2 * (scales[pair] & 0x0F) as i32) as f32;
            let db2 = d * (1 + 2 * (scales[pair] >> 4) as i32) as f32;
            let qh0 = qh_all[pair * 2] as usize;
            let qh1 = qh_all[pair * 2 + 1] as usize;

            let qs0 = &qs_all[pair * 16..pair * 16 + 8];
            let sg0 = &signs_all[pair * 8..pair * 8 + 4];
            for l in 0..4 {
                let g1 = IQ3S_GRID[(qs0[2 * l] as usize) | ((qh0 << (8 - 2 * l)) & 256)]
                    .to_le_bytes();
                let g2 = IQ3S_GRID[(qs0[2 * l + 1] as usize) | ((qh0 << (7 - 2 * l)) & 256)]
                    .to_le_bytes();
                for j in 0..4 {
                    let s1 = if (sg0[l] & KMASK_IQ2XS[j]) != 0 {
                        -1.0f32
                    } else {
                        1.0f32
                    };
                    let s2 = if (sg0[l] & KMASK_IQ2XS[j + 4]) != 0 {
                        -1.0f32
                    } else {
                        1.0f32
                    };
                    out_blk[out_idx + j] = db1 * (g1[j] as f32) * s1;
                    out_blk[out_idx + j + 4] = db1 * (g2[j] as f32) * s2;
                }
                out_idx += 8;
            }

            let qs1 = &qs_all[pair * 16 + 8..pair * 16 + 16];
            let sg1 = &signs_all[pair * 8 + 4..pair * 8 + 8];
            for l in 0..4 {
                let g1 = IQ3S_GRID[(qs1[2 * l] as usize) | ((qh1 << (8 - 2 * l)) & 256)]
                    .to_le_bytes();
                let g2 = IQ3S_GRID[(qs1[2 * l + 1] as usize) | ((qh1 << (7 - 2 * l)) & 256)]
                    .to_le_bytes();
                for j in 0..4 {
                    let s1 = if (sg1[l] & KMASK_IQ2XS[j]) != 0 {
                        -1.0f32
                    } else {
                        1.0f32
                    };
                    let s2 = if (sg1[l] & KMASK_IQ2XS[j + 4]) != 0 {
                        -1.0f32
                    } else {
                        1.0f32
                    };
                    out_blk[out_idx + j] = db2 * (g1[j] as f32) * s1;
                    out_blk[out_idx + j + 4] = db2 * (g2[j] as f32) * s2;
                }
                out_idx += 8;
            }
        }
    }
    Ok(())
}

/// Dequantizes `IQ1_S` (50 bytes / 256 elems: d: f16, qs[32], qh: [u16; 8]).
pub fn dequantize_iq1_s_to_f32(src: &[u8], dst: &mut [f32]) -> KernelResult<()> {
    if !dst.len().is_multiple_of(QK_K) || src.len() != (dst.len() / QK_K) * 50 {
        return Err(KernelError::InvalidDimension(
            "IQ1_S buffer length mismatch",
        ));
    }
    for (blk, out_blk) in src.chunks_exact(50).zip(dst.chunks_exact_mut(QK_K)) {
        let d = read_f16_le(&blk[0..2]);
        let qs_all = &blk[2..34];
        let qh_bytes = &blk[34..50];
        let mut out_idx = 0usize;
        for ib in 0..8 {
            let qh = read_u16_le(&qh_bytes[ib * 2..ib * 2 + 2]);
            let dl = d * (2 * ((qh >> 12) & 7) + 1) as f32;
            let delta = if (qh & 0x8000) != 0 {
                -IQ1S_DELTA
            } else {
                IQ1S_DELTA
            };
            let qs = &qs_all[ib * 4..(ib + 1) * 4];
            for (l, &q_byte) in qs.iter().enumerate() {
                let idx = (q_byte as usize) | ((((qh >> (3 * l)) & 7) as usize) << 8);
                let grid = IQ1S_GRID[idx].to_le_bytes();
                for &g in &grid {
                    out_blk[out_idx] = dl * ((g as i8) as f32 + delta);
                    out_idx += 1;
                }
            }
        }
    }
    Ok(())
}

/// Dequantizes `IQ1_M` (56 bytes / 256 elems: qs[32], qh[16], scales[8]).
pub fn dequantize_iq1_m_to_f32(src: &[u8], dst: &mut [f32]) -> KernelResult<()> {
    if !dst.len().is_multiple_of(QK_K) || src.len() != (dst.len() / QK_K) * 56 {
        return Err(KernelError::InvalidDimension(
            "IQ1_M buffer length mismatch",
        ));
    }
    for (blk, out_blk) in src.chunks_exact(56).zip(dst.chunks_exact_mut(QK_K)) {
        let qs_all = &blk[0..32];
        let qh_all = &blk[32..48];
        let sc_bytes = &blk[48..56];
        let sc = [
            read_u16_le(&sc_bytes[0..2]),
            read_u16_le(&sc_bytes[2..4]),
            read_u16_le(&sc_bytes[4..6]),
            read_u16_le(&sc_bytes[6..8]),
        ];
        let d_bits =
            (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) | ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000);
        let d = f16::from_bits(d_bits).to_f32();

        let mut out_idx = 0usize;
        for ib in 0..8 {
            let s_word = sc[ib / 2];
            let shift_base = 6 * (ib % 2);
            let dl1 = d * (2 * ((s_word >> shift_base) & 7) + 1) as f32;
            let dl2 = d * (2 * ((s_word >> (shift_base + 3)) & 7) + 1) as f32;

            let qs = &qs_all[ib * 4..(ib + 1) * 4];
            let qh = &qh_all[ib * 2..(ib + 1) * 2];
            let idx = [
                (qs[0] as usize) | (((qh[0] as usize) << 8) & 0x700),
                (qs[1] as usize) | (((qh[0] as usize) << 4) & 0x700),
                (qs[2] as usize) | (((qh[1] as usize) << 8) & 0x700),
                (qs[3] as usize) | (((qh[1] as usize) << 4) & 0x700),
            ];
            let delta = [
                if (qh[0] & 0x08) != 0 {
                    -IQ1S_DELTA
                } else {
                    IQ1S_DELTA
                },
                if (qh[0] & 0x80) != 0 {
                    -IQ1S_DELTA
                } else {
                    IQ1S_DELTA
                },
                if (qh[1] & 0x08) != 0 {
                    -IQ1S_DELTA
                } else {
                    IQ1S_DELTA
                },
                if (qh[1] & 0x80) != 0 {
                    -IQ1S_DELTA
                } else {
                    IQ1S_DELTA
                },
            ];
            for l in 0..2 {
                let grid = IQ1S_GRID[idx[l]].to_le_bytes();
                for &g in &grid {
                    out_blk[out_idx] = dl1 * ((g as i8) as f32 + delta[l]);
                    out_idx += 1;
                }
            }
            for l in 2..4 {
                let grid = IQ1S_GRID[idx[l]].to_le_bytes();
                for &g in &grid {
                    out_blk[out_idx] = dl2 * ((g as i8) as f32 + delta[l]);
                    out_idx += 1;
                }
            }
        }
    }
    Ok(())
}

/// Dequantizes `IQ4_XS` (136 bytes / 256 elems: d: f16, scales_h: u16, scales_l[4], qs[128]).
pub fn dequantize_iq4_xs_to_f32(src: &[u8], dst: &mut [f32]) -> KernelResult<()> {
    if !dst.len().is_multiple_of(QK_K) || src.len() != (dst.len() / QK_K) * 136 {
        return Err(KernelError::InvalidDimension(
            "IQ4_XS buffer length mismatch",
        ));
    }
    for (blk, out_blk) in src.chunks_exact(136).zip(dst.chunks_exact_mut(QK_K)) {
        let d = read_f16_le(&blk[0..2]);
        let scales_h = read_u16_le(&blk[2..4]);
        let scales_l = &blk[4..8];
        let qs_all = &blk[8..136];
        for ib in 0..8 {
            let ls = (((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F) as i32)
                | ((((scales_h >> (2 * ib)) & 3) as i32) << 4);
            let dl = d * (ls - 32) as f32;
            let qs = &qs_all[ib * 16..(ib + 1) * 16];
            let out_base = ib * 32;
            for j in 0..16 {
                out_blk[out_base + j] = dl * KVALUES_IQ4NL[(qs[j] & 0x0F) as usize] as f32;
                out_blk[out_base + j + 16] = dl * KVALUES_IQ4NL[(qs[j] >> 4) as usize] as f32;
            }
        }
    }
    Ok(())
}

/// Unified single-row dequantizer supporting every GGML & scalar dtype in Dreadnought.
pub fn dequantize_row_to_f32(dtype: DType, src: &[u8], dst: &mut [f32]) -> KernelResult<()> {
    match dtype {
        DType::F32 => {
            let f32s: &[f32] = bytemuck::cast_slice(src);
            if f32s.len() != dst.len() {
                return Err(KernelError::InvalidDimension("F32 row length mismatch"));
            }
            dst.copy_from_slice(f32s);
            Ok(())
        }
        DType::F16 => {
            let f16s: &[f16] = bytemuck::cast_slice(src);
            if f16s.len() != dst.len() {
                return Err(KernelError::InvalidDimension("F16 row length mismatch"));
            }
            for (d, &s) in dst.iter_mut().zip(f16s.iter()) {
                *d = s.to_f32();
            }
            Ok(())
        }
        DType::BF16 => {
            let bf16s: &[bf16] = bytemuck::cast_slice(src);
            if bf16s.len() != dst.len() {
                return Err(KernelError::InvalidDimension("BF16 row length mismatch"));
            }
            for (d, &s) in dst.iter_mut().zip(bf16s.iter()) {
                *d = s.to_f32();
            }
            Ok(())
        }
        DType::Q8_0 => dequantize_q8_0_to_f32(src, dst),
        DType::Q2K => dequantize_q2_k_to_f32(src, dst),
        DType::Q3K => dequantize_q3_k_to_f32(src, dst),
        DType::Q4KM => dequantize_q4_k_to_f32(src, dst),
        DType::Q5K => dequantize_q5_k_to_f32(src, dst),
        DType::Q6K => dequantize_q6_k_to_f32(src, dst),
        DType::IQ1S => dequantize_iq1_s_to_f32(src, dst),
        DType::IQ1M => dequantize_iq1_m_to_f32(src, dst),
        DType::IQ2XXS => dequantize_iq2_xxs_to_f32(src, dst),
        DType::IQ2XS => dequantize_iq2_xs_to_f32(src, dst),
        DType::IQ2S => dequantize_iq2_s_to_f32(src, dst),
        DType::IQ3XXS => dequantize_iq3_xxs_to_f32(src, dst),
        DType::IQ3S => dequantize_iq3_s_to_f32(src, dst),
        DType::IQ4XS => dequantize_iq4_xs_to_f32(src, dst),
        DType::I8 | DType::FP8E4M3 => Err(KernelError::InvalidDimension(
            "I8/FP8E4M3 row dequantization not implemented",
        )),
    }
}
