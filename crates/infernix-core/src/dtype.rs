//! Scalar tensor data types and bit-exact numeric format codecs
//! (`bf16`, `fp16`, `fp8_e4m3fn`, `e2m1`, `ue8m0`) per `tensor-formats.md`.

use half::{bf16, f16};

/// Tensor element scalar types matching Infernix `core/dtype.h`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum DType {
    BF16 = 0,
    FP32 = 1,
    I32 = 2,
    U8 = 3,
    I64 = 4,
    I8 = 5,
    FP16 = 6,
    Fp8E4M3Fn = 7,
}

/// Byte width of one scalar element of `dtype`.
pub const fn dtype_size(dtype: DType) -> usize {
    match dtype {
        DType::U8 | DType::I8 | DType::Fp8E4M3Fn => 1,
        DType::BF16 | DType::FP16 => 2,
        DType::FP32 | DType::I32 => 4,
        DType::I64 => 8,
    }
}

/// Exact expansion of a 16-bit BF16 word to IEEE binary32 (`f32`) without canonicalizing NaNs.
#[inline]
pub const fn bf16_bits_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Round-to-nearest-even conversion from `f32` to BF16 bit word.
#[inline]
pub fn f32_to_bf16_bits(val: f32) -> u16 {
    bf16::from_f32(val).to_bits()
}

/// Exact expansion of IEEE binary16 (`f16`) bits to `f32`.
#[inline]
pub fn fp16_bits_to_f32(bits: u16) -> f32 {
    f16::from_bits(bits).to_f32()
}

/// Round-to-nearest-even conversion from `f32` to FP16 bit word.
#[inline]
pub fn f32_to_fp16_bits(val: f32) -> u16 {
    f16::from_f32(val).to_bits()
}

/// Exact decoding of an E2M1 4-bit floating-point nibble (`0..=15`) per `tensor-formats.md §3.3`.
#[inline]
pub const fn decode_e2m1_f64(code: u8) -> f64 {
    const MAG: [f64; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let mag = MAG[(code & 0x07) as usize];
    if (code & 0x08) != 0 { -mag } else { mag }
}

/// Exact decoding of an E4M3FN byte (`0..=255`) per `tensor-formats.md §3.3`.
/// Returns `None` for the two NaN encodings (`0x7f` and `0xff`).
#[inline]
pub fn decode_e4m3fn_f64(word: u8) -> Option<f64> {
    let sign = if (word & 0x80) != 0 { -1.0 } else { 1.0 };
    let exp = (word >> 3) & 0x0f;
    let frac = word & 0x07;
    if exp == 15 && frac == 7 {
        return None;
    }
    if exp == 0 {
        if frac == 0 {
            return Some(if (word & 0x80) != 0 { -0.0 } else { 0.0 });
        }
        return Some(sign * (frac as f64) * 2.0f64.powi(-9));
    }
    let significand = 1.0 + (frac as f64) / 8.0;
    Some(sign * significand * 2.0f64.powi((exp as i32) - 7))
}

/// Exact decoding of an unsigned E8M0 power-of-two scale byte (`2^(word - 127)`).
/// Byte `0xff` is NaN and returns `None`.
#[inline]
pub fn decode_ue8m0_f64(word: u8) -> Option<f64> {
    if word == 0xff {
        return None;
    }
    Some(2.0f64.powi((word as i32) - 127))
}

/// Fast IEEE-754 bit-exact round-to-nearest (ties away? no, ties toward zero) encoder from non-negative `f32` magnitude to E4M3FN byte (`0x00..=0x7e`).
#[inline]
pub fn f32_abs_to_e4m3fn_u8(mag: f32) -> u8 {
    if mag <= 0.0 || mag.is_nan() {
        return 0;
    }
    if mag >= 448.0 {
        return 0x7e;
    }
    if mag < 0.015_625 {
        let scaled = mag * 512.0;
        let q = scaled as u32;
        return if (scaled - q as f32) > 0.5 {
            (q + 1) as u8
        } else {
            q as u8
        };
    }
    let bits = mag.to_bits();
    let e4 = ((bits >> 23) as i32) - 120;
    let frac = ((bits >> 20) & 0x07) as u8;
    let rem = bits & 0x000F_FFFF;
    let base = ((e4 as u8) << 3) | frac;
    if rem > 0x0008_0000 { base + 1 } else { base }
}

/// Fast signed `f32` to FP8 E4M3FN (`0x00..=0x7e`, sign bit `0x80` when negative and non-zero).
#[inline]
pub fn f32_to_e4m3fn_u8(val: f32) -> u8 {
    let mag_code = f32_abs_to_e4m3fn_u8(val.abs());
    if mag_code == 0 || val >= 0.0 {
        mag_code
    } else {
        mag_code | 0x80
    }
}

/// Branchless `f32` to 4-bit E2M1 nibble (`0..=15`) matching nearest-tie-down `decode_e2m1_f64`.
#[inline]
pub fn f32_to_e2m1_nibble(val: f32) -> u8 {
    let ax = val.abs();
    let best = u8::from(ax > 0.25)
        + u8::from(ax > 0.75)
        + u8::from(ax > 1.25)
        + u8::from(ax > 1.75)
        + u8::from(ax > 2.5)
        + u8::from(ax > 3.5)
        + u8::from(ax > 5.0);
    if best == 0 || val >= 0.0 {
        best
    } else {
        best | 0x08
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_e4m3fn_and_e2m1_encoders_match_table_oracle() {
        let tbl: Vec<f64> = (0u8..=0x7e)
            .map(|c| decode_e4m3fn_f64(c).unwrap())
            .collect();
        let ref_e4m3 = |x: f32| -> u8 {
            let mag = f64::from(x.abs());
            if mag <= 0.0 || mag.is_nan() {
                return 0;
            }
            let idx = tbl.partition_point(|&v| v < mag);
            let m = if idx == 0 {
                0
            } else if idx >= tbl.len() {
                (tbl.len() - 1) as u8
            } else if (tbl[idx] - mag) < (mag - tbl[idx - 1]) {
                idx as u8
            } else {
                (idx - 1) as u8
            };
            if m == 0 || x >= 0.0 { m } else { m | 0x80 }
        };
        for code in 0u8..=0x7e {
            let v = tbl[code as usize] as f32;
            assert_eq!(f32_abs_to_e4m3fn_u8(v), code);
            assert_eq!(
                f32_to_e4m3fn_u8(-v),
                if code == 0 { 0 } else { code | 0x80 }
            );
        }
        for i in 0..10_000 {
            let x = ((i as f32) * 0.001_37) - 5.0;
            assert_eq!(f32_to_e4m3fn_u8(x), ref_e4m3(x));
            let s = ((i as f32) * 0.13) - 600.0;
            assert_eq!(f32_to_e4m3fn_u8(s), ref_e4m3(s));
        }
        assert_eq!(f32_to_e4m3fn_u8(f32::NAN), 0);
        assert_eq!(f32_to_e2m1_nibble(-3.5), 0x08 | 5);
        assert_eq!(f32_to_e2m1_nibble(6.0), 7);
    }
}
