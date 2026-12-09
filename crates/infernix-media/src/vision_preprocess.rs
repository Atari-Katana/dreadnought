//! Vision frontend helpers: `smart_resize` pixel grid alignment and
//! CHW floating-point RGB normalization.

use crate::decode::Image;
use crate::error::{MediaError, MediaResult};

/// Maximum aspect ratio accepted by Qwen/Inkling Vision processors.
pub const MAX_ASPECT_RATIO: f64 = 200.0;

/// Computes aligned `(target_height, target_width)` divisible by `factor` within
/// `[min_pixels, max_pixels]` while preserving aspect ratio (rejecting extreme aspect ratios > 200).
pub fn smart_resize(
    height: u32,
    width: u32,
    factor: u32,
    min_pixels: u64,
    max_pixels: u64,
) -> MediaResult<(u32, u32)> {
    if height == 0 || width == 0 || factor == 0 {
        return Err(MediaError::InvalidInput(
            "smart_resize requires positive height, width, and factor".into(),
        ));
    }
    let h_f = f64::from(height);
    let w_f = f64::from(width);
    if h_f.max(w_f) / h_f.min(w_f) > MAX_ASPECT_RATIO {
        return Err(MediaError::InvalidInput(format!(
            "aspect ratio exceeds {MAX_ASPECT_RATIO} for {width}x{height}"
        )));
    }
    if min_pixels > max_pixels || max_pixels == 0 {
        return Err(MediaError::InvalidInput(
            "invalid smart_resize pixel bounds".into(),
        ));
    }

    let f_u64 = u64::from(factor);
    let f_f64 = f64::from(factor);
    let round_factor = |v: f64| -> u64 { ((v / f_f64).round() as u64).max(1) * f_u64 };

    let mut h_bar = round_factor(h_f);
    let mut w_bar = round_factor(w_f);

    if h_bar * w_bar > max_pixels {
        let beta = ((h_f * w_f) / (max_pixels as f64)).sqrt();
        h_bar = (((h_f / beta / f_f64).floor() as u64).max(1)) * f_u64;
        w_bar = (((w_f / beta / f_f64).floor() as u64).max(1)) * f_u64;
    } else if h_bar * w_bar < min_pixels {
        let beta = ((min_pixels as f64) / (h_f * w_f)).sqrt();
        h_bar = (((h_f * beta / f_f64).ceil() as u64).max(1)) * f_u64;
        w_bar = (((w_f * beta / f_f64).ceil() as u64).max(1)) * f_u64;
    }

    let final_h = u32::try_from(h_bar)
        .map_err(|_| MediaError::InvalidInput("smart_resize height overflow".into()))?;
    let final_w = u32::try_from(w_bar)
        .map_err(|_| MediaError::InvalidInput("smart_resize width overflow".into()))?;
    Ok((final_h, final_w))
}

/// Converts HWC `u8` RGB `[height, width, 3]` into normalized planar CHW `f32`
/// `((pixel / 255.0) - mean[c]) / std[c]`.
pub fn normalize_rgb_chw(image: &Image, mean: [f32; 3], std: [f32; 3]) -> Vec<f32> {
    let hw = (image.width as usize) * (image.height as usize);
    let mut out = vec![0.0f32; 3 * hw];
    let inv_std = [1.0 / std[0], 1.0 / std[1], 1.0 / std[2]];
    let inv_255 = 1.0f32 / 255.0f32;
    for (idx, px) in image.rgb.chunks_exact(3).enumerate() {
        out[idx] = (f32::from(px[0]) * inv_255 - mean[0]) * inv_std[0];
        out[hw + idx] = (f32::from(px[1]) * inv_255 - mean[1]) * inv_std[1];
        out[2 * hw + idx] = (f32::from(px[2]) * inv_255 - mean[2]) * inv_std[2];
    }
    out
}
