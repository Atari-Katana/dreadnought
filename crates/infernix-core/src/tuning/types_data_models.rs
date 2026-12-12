//! Artifact, text, media, and model-layer tunable configuration schemas.

use serde::{Deserialize, Serialize};

/// Tier-1 `.infernix` container, Safetensors reader, and ablation validation tunables.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ArtifactTuning {
    pub default_max_file_bytes: u64,
    pub reader_max_dir_bytes: u64,
    pub safetensors_max_header_bytes: u64,
    pub ablate_alpha_max: f64,
    pub ablate_min_norm: f64,
    pub ablate_gate_unit_tolerance: f64,
}

impl Default for ArtifactTuning {
    fn default() -> Self {
        Self {
            default_max_file_bytes: 32_000_000_000,
            reader_max_dir_bytes: 256 << 20,
            safetensors_max_header_bytes: 100 * 1024 * 1024,
            ablate_alpha_max: 4.0,
            ablate_min_norm: 0.5,
            ablate_gate_unit_tolerance: 1e-5,
        }
    }
}

/// Tier-1 tokenizer, BPE hash table, JSON schema lowering, and grammar cache tunables.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TextTuning {
    pub max_token_id: i64,
    pub bpe_min_capacity: usize,
    pub bpe_load_factor_divisor: usize,
    pub json_schema_opt_prop_cutoff: usize,
    pub json_schema_max_items_unroll_cutoff: usize,
    pub grammar_cache_max_entries: usize,
}

impl Default for TextTuning {
    fn default() -> Self {
        Self {
            max_token_id: 1_000_000,
            bpe_min_capacity: 8,
            bpe_load_factor_divisor: 2,
            json_schema_opt_prop_cutoff: 6,
            json_schema_max_items_unroll_cutoff: 8,
            grammar_cache_max_entries: 256,
        }
    }
}

/// Tier-1 image, video, PDF, remote fetch, and vision preprocessing policy tunables.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct MediaTuning {
    pub max_bytes: usize,
    pub max_decoded_pixels: u64,
    pub max_decoded_video_pixels: u64,
    pub max_video_source_frames: usize,
    pub max_video_duration_seconds: f64,
    pub remote_timeout_secs: u64,
    pub remote_max_bytes: usize,
    pub remote_max_redirects: usize,
    pub remote_cache_max_bytes: usize,
    pub video_max_frames: usize,
    pub video_fps: f64,
    pub video_max_width: u32,
    pub video_max_height: u32,
    pub video_max_frame_bytes: usize,
    pub pdf_max_render_aspect: f64,
    pub vision_max_aspect_ratio: f64,
}

impl Default for MediaTuning {
    fn default() -> Self {
        Self {
            max_bytes: 256 << 20,
            max_decoded_pixels: 64 * 1024 * 1024,
            max_decoded_video_pixels: 128 * 1024 * 1024,
            max_video_source_frames: 100_000,
            max_video_duration_seconds: 600.0,
            remote_timeout_secs: 30,
            remote_max_bytes: 64 * 1024 * 1024,
            remote_max_redirects: 5,
            remote_cache_max_bytes: 256 * 1024 * 1024,
            video_max_frames: 64,
            video_fps: 2.0,
            video_max_width: 1920,
            video_max_height: 1080,
            video_max_frame_bytes: 64 * 1024 * 1024,
            pdf_max_render_aspect: 100.0,
            vision_max_aspect_ratio: 200.0,
        }
    }
}

/// Tier-2 model weight placement, sticky ablation gate cache, vision, and drafter tunables.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ModelsTuning {
    pub vram_embed_headroom_bytes: u64,
    pub force_embedding_host: bool,
    pub ablate_gate_table_max_entries: usize,
    pub drafter_block_threads: u32,
    pub drafter_default_mtp_steps: u32,
    pub vision_max_merged_tokens: u32,
}

impl Default for ModelsTuning {
    fn default() -> Self {
        Self {
            vram_embed_headroom_bytes: 1u64 << 30,
            force_embedding_host: false,
            ablate_gate_table_max_entries: 16_384,
            drafter_block_threads: 256,
            drafter_default_mtp_steps: 4,
            vision_max_merged_tokens: 32_768,
        }
    }
}
