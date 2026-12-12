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
    let max_aspect = infernix_core::tuning::active_tuning()
        .media
        .vision_max_aspect_ratio;
    let h_f = f64::from(height);
    let w_f = f64::from(width);
    if h_f.max(w_f) / h_f.min(w_f) > max_aspect {
        return Err(MediaError::InvalidInput(format!(
            "aspect ratio exceeds {max_aspect} for {width}x{height}"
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

    if h_bar.saturating_mul(w_bar) > max_pixels {
        let beta = ((h_f * w_f) / (max_pixels as f64)).sqrt();
        h_bar = (((h_f / beta / f_f64).floor() as u64).max(1)) * f_u64;
        w_bar = (((w_f / beta / f_f64).floor() as u64).max(1)) * f_u64;
    } else if h_bar.saturating_mul(w_bar) < min_pixels {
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

/// Output of [`patchify_images_spatial`]: spatial-merged normalized Vision patches.
#[derive(Debug, Clone, PartialEq)]
pub struct SpatialPatchBatch {
    pub grid_t: usize,
    pub grid_h: usize,
    pub grid_w: usize,
    pub patch_dim: usize,
    pub num_patches: usize,
    pub data: Vec<f32>,
}

/// Converts one or more uniform-size RGB [`Image`] frames into spatial-merged
/// `[num_patches, patch_dim]` normalized `f32` patches matching Qwen/Inkling Vision.
///
/// If `images.len()` is not a multiple of `temporal_patch_size`, the final frame is repeated.
pub fn patchify_images_spatial(
    images: &[Image],
    patch_size: usize,
    temporal_patch_size: usize,
    spatial_merge_size: usize,
    mean: [f32; 3],
    std: [f32; 3],
) -> MediaResult<SpatialPatchBatch> {
    if images.is_empty() {
        return Err(MediaError::InvalidInput(
            "patchify_images_spatial requires at least one image".into(),
        ));
    }
    if patch_size == 0 || temporal_patch_size == 0 || spatial_merge_size == 0 {
        return Err(MediaError::InvalidInput(
            "patchify_images_spatial requires positive patch, temporal, and merge sizes".into(),
        ));
    }
    if mean.iter().any(|m| !m.is_finite()) || std.iter().any(|s| !s.is_finite() || *s == 0.0) {
        return Err(MediaError::InvalidInput(
            "patchify_images_spatial requires finite mean and non-zero finite std".into(),
        ));
    }

    let w = images[0].width as usize;
    let h = images[0].height as usize;
    if w == 0 || h == 0 {
        return Err(MediaError::InvalidInput(
            "patchify_images_spatial requires positive image dimensions".into(),
        ));
    }
    let expected_rgb = w
        .checked_mul(h)
        .and_then(|p| p.checked_mul(3))
        .ok_or_else(|| MediaError::BudgetExceeded("image RGB byte count overflow".into()))?;
    for (idx, img) in images.iter().enumerate() {
        if img.width as usize != w || img.height as usize != h || img.rgb.len() != expected_rgb {
            return Err(MediaError::InvalidInput(format!(
                "frame {idx} dimensions/buffer ({}x{}, {}B) disagree with frame 0 ({w}x{h}, {expected_rgb}B)",
                img.width,
                img.height,
                img.rgb.len()
            )));
        }
    }

    let cell = patch_size
        .checked_mul(spatial_merge_size)
        .ok_or_else(|| MediaError::InvalidInput("vision cell size overflow".into()))?;
    if !w.is_multiple_of(cell) || !h.is_multiple_of(cell) {
        return Err(MediaError::InvalidInput(format!(
            "image dimensions {w}x{h} must be divisible by patch_size*spatial_merge_size ({cell})"
        )));
    }

    let padded_frames = images.len().div_ceil(temporal_patch_size) * temporal_patch_size;
    let grid_t = padded_frames / temporal_patch_size;
    let grid_h = h / patch_size;
    let grid_w = w / patch_size;
    let patch_dim = 3usize
        .checked_mul(temporal_patch_size)
        .and_then(|v| v.checked_mul(patch_size))
        .and_then(|v| v.checked_mul(patch_size))
        .ok_or_else(|| MediaError::BudgetExceeded("patch_dim overflow".into()))?;
    let num_patches = grid_t
        .checked_mul(grid_h)
        .and_then(|v| v.checked_mul(grid_w))
        .ok_or_else(|| MediaError::BudgetExceeded("num_patches overflow".into()))?;
    let total_elems = num_patches
        .checked_mul(patch_dim)
        .ok_or_else(|| MediaError::BudgetExceeded("patch buffer overflow".into()))?;

    let inv_std = [1.0f32 / std[0], 1.0f32 / std[1], 1.0f32 / std[2]];
    let inv_255 = 1.0f32 / 255.0f32;
    let mut data = Vec::with_capacity(total_elems);
    let merge_blocks_y = grid_h / spatial_merge_size;
    let merge_blocks_x = grid_w / spatial_merge_size;

    for t in 0..grid_t {
        for by in 0..merge_blocks_y {
            for bx in 0..merge_blocks_x {
                for sy in 0..spatial_merge_size {
                    for sx in 0..spatial_merge_size {
                        let py = by * spatial_merge_size + sy;
                        let px = bx * spatial_merge_size + sx;
                        for c in 0..3 {
                            for dt in 0..temporal_patch_size {
                                let frame_idx =
                                    (t * temporal_patch_size + dt).min(images.len() - 1);
                                let rgb = &images[frame_idx].rgb;
                                for dy in 0..patch_size {
                                    let row_base =
                                        ((py * patch_size + dy) * w + px * patch_size) * 3 + c;
                                    for dx in 0..patch_size {
                                        let px_val = rgb[row_base + dx * 3];
                                        let norm =
                                            (f32::from(px_val) * inv_255 - mean[c]) * inv_std[c];
                                        data.push(norm);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    Ok(SpatialPatchBatch {
        grid_t,
        grid_h,
        grid_w,
        patch_dim,
        num_patches,
        data,
    })
}
