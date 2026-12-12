//! Video metadata probing (`ffprobe`) and RGB24 frame decoding (`ffmpeg`).
//! Fails honestly with [`MediaError::VideoUnavailable`] if `ffmpeg`/`ffprobe` is missing or errors.

use std::path::Path;
use std::process::Command;

use serde_json::Value;

use crate::decode::Image;
use crate::error::{MediaError, MediaResult};

/// Uncompressed RGB24 decoded video frame ready for [`crate::vision_preprocess::patchify_images_spatial`].
pub type RgbImage = Image;

/// Frame extraction & resource-limit policy for [`decode_video_frames`].
#[derive(Debug, Clone, Copy)]
pub struct VideoDecodeOptions {
    pub max_frames: usize,
    pub fps: f64,
    pub max_width: u32,
    pub max_height: u32,
    pub max_frame_bytes: usize,
}

impl Default for VideoDecodeOptions {
    fn default() -> Self {
        let m = &infernix_core::tuning::active_tuning().media;
        Self {
            max_frames: m.video_max_frames,
            fps: m.video_fps,
            max_width: m.video_max_width,
            max_height: m.video_max_height,
            max_frame_bytes: m.video_max_frame_bytes,
        }
    }
}

/// Container and primary video stream metadata extracted by `ffprobe`.
#[derive(Debug, Clone, PartialEq)]
pub struct VideoMetadata {
    pub width: u32,
    pub height: u32,
    pub duration_secs: Option<f64>,
    pub fps: Option<f64>,
    pub frame_count: Option<u64>,
    pub codec: Option<String>,
    pub format_name: Option<String>,
}

fn run_media_cmd(primary: &str, fallback: Option<&str>, args: &[&str]) -> MediaResult<Vec<u8>> {
    let exec = |bin: &str| Command::new(bin).args(args).output();
    let output = match exec(primary) {
        Ok(out) => out,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => match fallback {
            Some(fb) => exec(fb).map_err(|err| {
                MediaError::VideoUnavailable(format!("'{primary}' / '{fb}' not available: {err}"))
            })?,
            None => {
                return Err(MediaError::VideoUnavailable(format!(
                    "'{primary}' binary not available: {e}"
                )));
            }
        },
        Err(e) => {
            return Err(MediaError::VideoUnavailable(format!(
                "failed to invoke '{primary}': {e}"
            )));
        }
    };
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(MediaError::VideoUnavailable(format!(
            "'{primary}' exited with {}: {}",
            output.status,
            stderr.trim()
        )));
    }
    Ok(output.stdout)
}

fn parse_rate(rate: &str) -> Option<f64> {
    if let Some((num, den)) = rate.split_once('/') {
        let n: f64 = num.trim().parse().ok()?;
        let d: f64 = den.trim().parse().ok()?;
        (d > 0.0 && n.is_finite() && d.is_finite()).then_some(n / d)
    } else {
        rate.trim().parse::<f64>().ok().filter(|v| v.is_finite())
    }
}

fn parse_num_str<T: std::str::FromStr>(v: Option<&Value>) -> Option<T> {
    let val = v?;
    val.as_str()
        .and_then(|s| s.trim().parse::<T>().ok())
        .or_else(|| val.to_string().trim_matches('"').parse::<T>().ok())
}

/// Probes video stream and container metadata via `ffprobe` JSON output.
pub fn probe_video_metadata(path: &Path) -> MediaResult<VideoMetadata> {
    probe_video_metadata_with_bin(path, "ffprobe", Some("/usr/bin/ffprobe"))
}

/// Probes video stream metadata using an explicit `ffprobe` binary path.
pub fn probe_video_metadata_with_bin(
    path: &Path,
    ffprobe_bin: &str,
    fallback_bin: Option<&str>,
) -> MediaResult<VideoMetadata> {
    let path_str = path
        .to_str()
        .ok_or_else(|| MediaError::InvalidInput("video path is not valid UTF-8".into()))?;
    let args = [
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,r_frame_rate,avg_frame_rate,nb_frames,codec_name",
        "-show_entries",
        "format=duration,format_name",
        "-of",
        "json",
        "-i",
        path_str,
    ];
    let stdout = run_media_cmd(ffprobe_bin, fallback_bin, &args)?;
    let json: Value = serde_json::from_slice(&stdout)
        .map_err(|e| MediaError::InvalidInput(format!("invalid ffprobe JSON: {e}")))?;
    let stream = json
        .get("streams")
        .and_then(Value::as_array)
        .and_then(|arr| arr.first())
        .ok_or_else(|| MediaError::InvalidInput("no video stream found in container".into()))?;
    let width = stream
        .get("width")
        .and_then(Value::as_u64)
        .and_then(|v| u32::try_from(v).ok())
        .filter(|&w| w > 0)
        .ok_or_else(|| MediaError::InvalidInput("ffprobe stream missing positive width".into()))?;
    let height = stream
        .get("height")
        .and_then(Value::as_u64)
        .and_then(|v| u32::try_from(v).ok())
        .filter(|&h| h > 0)
        .ok_or_else(|| MediaError::InvalidInput("ffprobe stream missing positive height".into()))?;

    let fps = stream
        .get("avg_frame_rate")
        .or_else(|| stream.get("r_frame_rate"))
        .and_then(Value::as_str)
        .and_then(parse_rate);
    let frame_count = parse_num_str::<u64>(stream.get("nb_frames"));
    let codec = stream
        .get("codec_name")
        .and_then(Value::as_str)
        .map(str::to_owned);
    let format = json.get("format");
    let duration_secs = format.and_then(|f| parse_num_str::<f64>(f.get("duration")));
    let format_name = format
        .and_then(|f| f.get("format_name"))
        .and_then(Value::as_str)
        .map(str::to_owned);

    Ok(VideoMetadata {
        width,
        height,
        duration_secs,
        fps,
        frame_count,
        codec,
        format_name,
    })
}

/// Decodes sampled RGB24 frames from `path` via `ffmpeg` ready for [`crate::vision_preprocess::patchify_images_spatial`].
pub fn decode_video_frames(path: &Path, opts: &VideoDecodeOptions) -> MediaResult<Vec<RgbImage>> {
    decode_video_frames_with_bin(
        path,
        opts,
        "ffprobe",
        Some("/usr/bin/ffprobe"),
        "ffmpeg",
        Some("/usr/bin/ffmpeg"),
    )
}

/// Decodes video frames using explicit `ffprobe`/`ffmpeg` binary paths.
pub fn decode_video_frames_with_bin(
    path: &Path,
    opts: &VideoDecodeOptions,
    ffprobe_bin: &str,
    ffprobe_fallback: Option<&str>,
    ffmpeg_bin: &str,
    ffmpeg_fallback: Option<&str>,
) -> MediaResult<Vec<RgbImage>> {
    if opts.max_frames == 0
        || !opts.fps.is_finite()
        || opts.fps <= 0.0
        || opts.max_width == 0
        || opts.max_height == 0
        || opts.max_frame_bytes == 0
    {
        return Err(MediaError::InvalidInput(
            "VideoDecodeOptions requires positive bounds".into(),
        ));
    }
    let meta = probe_video_metadata_with_bin(path, ffprobe_bin, ffprobe_fallback)?;
    let (out_w, out_h) = if meta.width <= opts.max_width && meta.height <= opts.max_height {
        (meta.width, meta.height)
    } else {
        let scale = (f64::from(opts.max_width) / f64::from(meta.width))
            .min(f64::from(opts.max_height) / f64::from(meta.height));
        (
            ((f64::from(meta.width) * scale).floor() as u32).max(1),
            ((f64::from(meta.height) * scale).floor() as u32).max(1),
        )
    };
    let frame_bytes = (out_w as usize)
        .checked_mul(out_h as usize)
        .and_then(|p| p.checked_mul(3))
        .ok_or_else(|| MediaError::BudgetExceeded("video frame byte size overflow".into()))?;
    if frame_bytes > opts.max_frame_bytes {
        return Err(MediaError::BudgetExceeded(format!(
            "video frame size {frame_bytes} exceeds max_frame_bytes {}",
            opts.max_frame_bytes
        )));
    }

    let path_str = path
        .to_str()
        .ok_or_else(|| MediaError::InvalidInput("video path is not valid UTF-8".into()))?;
    let vf = if (out_w, out_h) == (meta.width, meta.height) {
        format!("fps={}", opts.fps)
    } else {
        format!("fps={},scale={out_w}:{out_h}", opts.fps)
    };
    let max_frames_str = opts.max_frames.to_string();
    let args = [
        "-v",
        "error",
        "-i",
        path_str,
        "-vf",
        &vf,
        "-frames:v",
        &max_frames_str,
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ];
    let raw = run_media_cmd(ffmpeg_bin, ffmpeg_fallback, &args)?;
    if raw.is_empty() {
        return Err(MediaError::InvalidInput(
            "ffmpeg produced zero video frames".into(),
        ));
    }
    if !raw.len().is_multiple_of(frame_bytes) {
        return Err(MediaError::InvalidInput(format!(
            "ffmpeg rawvideo length {} not divisible by frame_bytes {frame_bytes}",
            raw.len()
        )));
    }
    Ok(raw
        .chunks_exact(frame_bytes)
        .take(opts.max_frames)
        .map(|chunk| RgbImage {
            width: out_w,
            height: out_h,
            rgb: chunk.to_vec(),
            alpha: Vec::new(),
        })
        .collect())
}
