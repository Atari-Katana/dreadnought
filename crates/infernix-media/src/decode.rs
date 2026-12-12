//! Image inspection, decoding (JPEG, PNG, WebP, GIF, BMP, and raw `IFXRGB24`),
//! and strict pixel/byte budget enforcement (`src/media/decode/decode.h`).

use std::io::Cursor;

use image::ImageReader;

use crate::error::{MediaError, MediaResult};

/// 8-byte magic header for Infernix uncompressed raw RGB images.
pub const RAW_RGB_MAGIC: &[u8; 8] = b"IFXRGB24";

/// Fixed 16-byte `IFXRGB24` header (`magic: 8B`, `width: u32 LE`, `height: u32 LE`).
pub const RAW_RGB_HEADER_BYTES: usize = 16;

/// Resource limits and alpha behavior controlling image/video decoding.
#[derive(Debug, Clone, Copy)]
pub struct MediaPolicy {
    pub max_bytes: usize,
    pub max_decoded_pixels: u64,
    pub max_decoded_video_pixels: u64,
    pub max_video_source_frames: usize,
    pub max_video_duration_seconds: f64,
    pub keep_alpha: bool,
}

impl Default for MediaPolicy {
    fn default() -> Self {
        let m = &infernix_core::tuning::active_tuning().media;
        Self {
            max_bytes: m.max_bytes,
            max_decoded_pixels: m.max_decoded_pixels,
            max_decoded_video_pixels: m.max_decoded_video_pixels,
            max_video_source_frames: m.max_video_source_frames,
            max_video_duration_seconds: m.max_video_duration_seconds,
            keep_alpha: false,
        }
    }
}

/// Decoded RGB (and optional alpha) raster image in row-major `[H, W, 3]` order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Image {
    pub width: u32,
    pub height: u32,
    pub rgb: Vec<u8>,
    /// Populated only when `MediaPolicy::keep_alpha` is set and source carries transparency.
    pub alpha: Vec<u8>,
}

/// Image display dimensions returned by header/container inspection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageInfo {
    pub width: u32,
    pub height: u32,
}

/// Encodes row-major `[height, width, 3]` RGB bytes into Infernix's `IFXRGB24` raw container.
pub fn encode_raw_rgb(width: u32, height: u32, rgb: &[u8]) -> MediaResult<Vec<u8>> {
    if width == 0 || height == 0 {
        return Err(MediaError::InvalidInput(
            "encode_raw_rgb requires positive dimensions".into(),
        ));
    }
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|p| p.checked_mul(3))
        .ok_or_else(|| MediaError::InvalidInput("raw RGB size overflow".into()))?;
    if rgb.len() != expected {
        return Err(MediaError::InvalidInput(format!(
            "encode_raw_rgb expected {expected} bytes for {width}x{height}, got {}",
            rgb.len()
        )));
    }
    let mut out = Vec::with_capacity(RAW_RGB_HEADER_BYTES + rgb.len());
    out.extend_from_slice(RAW_RGB_MAGIC);
    out.extend_from_slice(&width.to_le_bytes());
    out.extend_from_slice(&height.to_le_bytes());
    out.extend_from_slice(rgb);
    Ok(out)
}

fn check_policy_budget(width: u32, height: u32, policy: &MediaPolicy) -> MediaResult<()> {
    if width == 0 || height == 0 {
        return Err(MediaError::InvalidInput(
            "image dimensions must be positive".into(),
        ));
    }
    let pixels = u64::from(width) * u64::from(height);
    if pixels > policy.max_decoded_pixels {
        return Err(MediaError::BudgetExceeded(format!(
            "decoded pixel count {pixels} exceeds budget {}",
            policy.max_decoded_pixels
        )));
    }
    Ok(())
}

fn try_decode_raw_rgb(bytes: &[u8], policy: &MediaPolicy) -> Option<MediaResult<Image>> {
    if bytes.len() < RAW_RGB_HEADER_BYTES || &bytes[0..8] != RAW_RGB_MAGIC {
        return None;
    }
    let width = u32::from_le_bytes(bytes[8..12].try_into().expect("4B"));
    let height = u32::from_le_bytes(bytes[12..16].try_into().expect("4B"));
    if let Err(err) = check_policy_budget(width, height, policy) {
        return Some(Err(err));
    }
    let expected = match (width as usize)
        .checked_mul(height as usize)
        .and_then(|p| p.checked_mul(3))
    {
        Some(v) => v,
        None => {
            return Some(Err(MediaError::InvalidInput(
                "IFXRGB24 dimension overflow".into(),
            )));
        }
    };
    if bytes.len() != RAW_RGB_HEADER_BYTES + expected {
        return Some(Err(MediaError::InvalidInput(format!(
            "IFXRGB24 expected {} total bytes, got {}",
            RAW_RGB_HEADER_BYTES + expected,
            bytes.len()
        ))));
    }
    Some(Ok(Image {
        width,
        height,
        rgb: bytes[RAW_RGB_HEADER_BYTES..].to_vec(),
        alpha: Vec::new(),
    }))
}

/// Inspects image dimensions while enforcing policy limits on compressed input size and decoded pixels.
pub fn inspect_image(bytes: &[u8], policy: &MediaPolicy) -> MediaResult<ImageInfo> {
    if bytes.len() > policy.max_bytes {
        return Err(MediaError::BudgetExceeded(format!(
            "input length {} exceeds max_bytes {}",
            bytes.len(),
            policy.max_bytes
        )));
    }
    if bytes.len() >= RAW_RGB_HEADER_BYTES && &bytes[0..8] == RAW_RGB_MAGIC {
        let width = u32::from_le_bytes(bytes[8..12].try_into().expect("4B"));
        let height = u32::from_le_bytes(bytes[12..16].try_into().expect("4B"));
        check_policy_budget(width, height, policy)?;
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|p| p.checked_mul(3))
            .ok_or_else(|| MediaError::InvalidInput("IFXRGB24 overflow".into()))?;
        if bytes.len() != RAW_RGB_HEADER_BYTES + expected {
            return Err(MediaError::InvalidInput(
                "truncated IFXRGB24 payload".into(),
            ));
        }
        return Ok(ImageInfo { width, height });
    }

    let reader = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| MediaError::InvalidInput(e.to_string()))?;
    if reader.format().is_none() {
        return Err(MediaError::InvalidInput("unrecognized image format".into()));
    }
    let (width, height) = reader
        .into_dimensions()
        .map_err(|e| MediaError::InvalidInput(e.to_string()))?;
    check_policy_budget(width, height, policy)?;
    Ok(ImageInfo { width, height })
}

/// Decodes a still image into row-major RGB (`alpha` populated if `policy.keep_alpha` and source has alpha).
pub fn decode_image(bytes: &[u8], policy: &MediaPolicy) -> MediaResult<Image> {
    if bytes.len() > policy.max_bytes {
        return Err(MediaError::BudgetExceeded(format!(
            "input length {} exceeds max_bytes {}",
            bytes.len(),
            policy.max_bytes
        )));
    }
    if let Some(res) = try_decode_raw_rgb(bytes, policy) {
        return res;
    }

    let reader = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| MediaError::InvalidInput(e.to_string()))?;
    if reader.format().is_none() {
        return Err(MediaError::InvalidInput("unrecognized image format".into()));
    }
    let (width, height) = reader
        .into_dimensions()
        .map_err(|e| MediaError::InvalidInput(e.to_string()))?;
    check_policy_budget(width, height, policy)?;

    let dyn_img = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| MediaError::InvalidInput(e.to_string()))?
        .decode()
        .map_err(|e| MediaError::InvalidInput(format!("image decode failed: {e}")))?;

    let has_alpha = dyn_img.color().has_alpha();
    if policy.keep_alpha && has_alpha {
        let rgba = dyn_img.to_rgba8();
        let (w, h) = rgba.dimensions();
        let raw = rgba.into_raw();
        let mut rgb = Vec::with_capacity((w as usize) * (h as usize) * 3);
        let mut alpha = Vec::with_capacity((w as usize) * (h as usize));
        for px in raw.chunks_exact(4) {
            rgb.extend_from_slice(&px[0..3]);
            alpha.push(px[3]);
        }
        return Ok(Image {
            width: w,
            height: h,
            rgb,
            alpha,
        });
    }

    let rgb8 = dyn_img.to_rgb8();
    let (w, h) = rgb8.dimensions();
    Ok(Image {
        width: w,
        height: h,
        rgb: rgb8.into_raw(),
        alpha: Vec::new(),
    })
}
