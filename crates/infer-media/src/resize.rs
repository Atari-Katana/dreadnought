//! Separable Pillow/torchvision Keys (`a = -0.5`) antialiased bicubic image resampler
//! matching `src/media/decode/resize.h`.

use crate::decode::Image;
use crate::error::{MediaError, MediaResult};

#[inline]
fn cubic_keys(x: f64) -> f64 {
    let ax = x.abs();
    if ax < 1.0 {
        // (-0.5 + 2) * x^3 - (-0.5 + 3) * x^2 + 1 = 1.5*x^3 - 2.5*x^2 + 1
        ((1.5 * ax - 2.5) * ax * ax) + 1.0
    } else if ax < 2.0 {
        // -0.5*x^3 + 2.5*x^2 - 4*x + 2
        ((-0.5 * ax + 2.5) * ax - 4.0) * ax + 2.0
    } else {
        0.0
    }
}

struct TapWeights {
    starts: Vec<usize>,
    lens: Vec<usize>,
    weights: Vec<f32>,
}

fn build_weights(src_len: usize, dst_len: usize) -> TapWeights {
    let scale = (src_len as f64) / (dst_len as f64);
    let filter_scale = scale.max(1.0);
    let support = 2.0 * filter_scale;

    let mut starts = Vec::with_capacity(dst_len);
    let mut lens = Vec::with_capacity(dst_len);
    let mut weights = Vec::new();

    for out_i in 0..dst_len {
        let center = (out_i as f64 + 0.5) * scale;
        let xmin = ((center - support + 0.5).floor() as isize).max(0) as usize;
        let xmax = (((center + support + 0.5).floor() as isize).min(src_len as isize)) as usize;
        let count = xmax.saturating_sub(xmin);
        starts.push(xmin);
        lens.push(count);

        let inv_scale = 1.0 / filter_scale;
        let base_idx = weights.len();
        let mut sum = 0.0f64;
        for sx in xmin..xmax {
            let w = cubic_keys(((sx as f64 + 0.5) - center) * inv_scale);
            sum += w;
            weights.push(w as f32);
        }
        if sum != 0.0 {
            for sx in xmin..xmax {
                let w = cubic_keys(((sx as f64 + 0.5) - center) * inv_scale) / sum;
                weights[base_idx + (sx - xmin)] = w as f32;
            }
        }
    }

    TapWeights {
        starts,
        lens,
        weights,
    }
}

#[inline]
fn round_clamp_u8(val: f32) -> u8 {
    // IEEE round-to-nearest-even via f64::round_ties_even, clamped to [0, 255].
    let clamped = f64::from(val).clamp(0.0, 255.0);
    clamped.round_ties_even() as u8
}

/// Resamples `input` to `(dst_w, dst_h)` using Pillow's antialiased Keys bicubic filter (`a = -0.5`).
/// Horizontal pass executes first (rounding intermediate pixels to u8), then vertical pass.
pub fn resize_bicubic(input: &Image, dst_w: u32, dst_h: u32) -> MediaResult<Image> {
    if input.width == 0 || input.height == 0 || dst_w == 0 || dst_h == 0 {
        return Err(MediaError::InvalidInput(
            "resize_bicubic requires positive dimensions".into(),
        ));
    }
    let sw = input.width as usize;
    let sh = input.height as usize;
    let dw = dst_w as usize;
    let dh = dst_h as usize;

    let expected_src = sw
        .checked_mul(sh)
        .and_then(|v| v.checked_mul(3))
        .ok_or_else(|| MediaError::InvalidInput("source dimensions overflow".into()))?;
    if input.rgb.len() != expected_src {
        return Err(MediaError::InvalidInput(
            "input Image buffer length disagrees with width*height*3".into(),
        ));
    }
    if sw == dw && sh == dh {
        return Ok(Image {
            width: dst_w,
            height: dst_h,
            rgb: input.rgb.clone(),
            alpha: Vec::new(),
        });
    }

    // 1. Horizontal pass: [sh, sw, 3] -> [sh, dw, 3]
    let horiz = if sw == dw {
        input.rgb.clone()
    } else {
        let tw = build_weights(sw, dw);
        let mid_len = sh
            .checked_mul(dw)
            .and_then(|v| v.checked_mul(3))
            .ok_or_else(|| MediaError::InvalidInput("intermediate dimensions overflow".into()))?;
        let mut mid = vec![0u8; mid_len];
        let mut w_off = 0usize;
        let mut offsets = Vec::with_capacity(dw);
        for &len in &tw.lens {
            offsets.push(w_off);
            w_off += len;
        }
        for y in 0..sh {
            let src_row = &input.rgb[y * sw * 3..(y + 1) * sw * 3];
            let dst_row = &mut mid[y * dw * 3..(y + 1) * dw * 3];
            for (x, &off) in offsets.iter().enumerate() {
                let start = tw.starts[x];
                let len = tw.lens[x];
                let w_slice = &tw.weights[off..off + len];
                let (mut r, mut g, mut b) = (0.0f32, 0.0f32, 0.0f32);
                for (t, &w) in w_slice.iter().enumerate() {
                    let sp = (start + t) * 3;
                    r += f32::from(src_row[sp]) * w;
                    g += f32::from(src_row[sp + 1]) * w;
                    b += f32::from(src_row[sp + 2]) * w;
                }
                let dp = x * 3;
                dst_row[dp] = round_clamp_u8(r);
                dst_row[dp + 1] = round_clamp_u8(g);
                dst_row[dp + 2] = round_clamp_u8(b);
            }
        }
        mid
    };

    // 2. Vertical pass: [sh, dw, 3] -> [dh, dw, 3]
    let rgb = if sh == dh {
        horiz
    } else {
        let th = build_weights(sh, dh);
        let out_len = dh
            .checked_mul(dw)
            .and_then(|v| v.checked_mul(3))
            .ok_or_else(|| MediaError::InvalidInput("output dimensions overflow".into()))?;
        let mut out = vec![0u8; out_len];
        let mut w_off = 0usize;
        let mut offsets = Vec::with_capacity(dh);
        for &len in &th.lens {
            offsets.push(w_off);
            w_off += len;
        }
        for y in 0..dh {
            let start = th.starts[y];
            let len = th.lens[y];
            let w_slice = &th.weights[offsets[y]..offsets[y] + len];
            let dst_row = &mut out[y * dw * 3..(y + 1) * dw * 3];
            for x in 0..dw {
                let (mut r, mut g, mut b) = (0.0f32, 0.0f32, 0.0f32);
                for (t, &w) in w_slice.iter().enumerate() {
                    let sp = ((start + t) * dw + x) * 3;
                    r += f32::from(horiz[sp]) * w;
                    g += f32::from(horiz[sp + 1]) * w;
                    b += f32::from(horiz[sp + 2]) * w;
                }
                let dp = x * 3;
                dst_row[dp] = round_clamp_u8(r);
                dst_row[dp + 1] = round_clamp_u8(g);
                dst_row[dp + 2] = round_clamp_u8(b);
            }
        }
        out
    };

    Ok(Image {
        width: dst_w,
        height: dst_h,
        rgb,
        alpha: Vec::new(),
    })
}
