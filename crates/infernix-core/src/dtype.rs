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
