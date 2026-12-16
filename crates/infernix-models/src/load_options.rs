//! Model load-time options mirroring `src/models/load_options.h`.

use std::path::PathBuf;

use infernix_core::kv_format::KvCacheStorage;

use crate::registry::Architecture;

/// Intended runtime role for a loaded model instance.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EnginePurpose {
    #[default]
    Generation,
    Scoring,
}

/// Speculative decoding backend configured on load.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SpeculativeBackend {
    #[default]
    None,
    Mtp,
    DFlash,
    DFlash2,
    DSpark,
    DSpine,
}

/// Draft proposal head selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ProposalHead {
    #[default]
    Full,
    Optimized,
}

/// Vision tower device/host offloading policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum VisionOffload {
    #[default]
    Auto,
    On,
    Off,
}

/// Complete model loading configuration passed to architecture loaders.
#[derive(Debug, Clone, PartialEq)]
pub struct LoadOptions {
    pub purpose: EnginePurpose,
    pub vision: bool,
    pub vision_offload: bool,
    pub vision_max_merged_tokens: u32,
    pub speculative: SpeculativeBackend,
    pub proposal_head: ProposalHead,
    pub rope_yarn_factor: f32,
    pub lossless: bool,
    pub reference: bool,
    pub reference_kv: KvCacheStorage,
    pub expert_a4_activations: bool,
    pub expert_a16_activations: bool,
    pub a16_activations: bool,
    pub a8_dense: bool,
    pub stream_experts: bool,
    pub resident_experts: bool,
    pub expert_csf: bool,
    pub draft_model: Option<PathBuf>,
    pub lora: Option<PathBuf>,
    pub loop_adapter: Option<PathBuf>,
    pub loop_passes: u32,
    pub loop_cd_omega: f32,
    pub loop_default_passes: u32,
    pub loop_prompt_split: bool,
    pub ablate: Option<PathBuf>,
    pub proposal_head_screen: bool,
    pub lm_head_screen: bool,
    pub screened_lm_head: bool,
    pub embedding_host: bool,
    pub mtp_expert_pool: bool,
    pub pack_bf16: bool,
    pub hc_q8_repack: bool,
    pub prompt_q8: bool,
    pub q8_weights: bool,
    pub beacon_adapter: Option<PathBuf>,
    pub beacon_interval: usize,
    pub beacon_ratio: usize,
    pub kv_sink_tokens: usize,
    pub kv_window_tokens: usize,
}

impl Default for LoadOptions {
    fn default() -> Self {
        let models = &infernix_core::tuning::active_tuning().models;
        Self {
            purpose: EnginePurpose::Generation,
            vision: false,
            vision_offload: false,
            vision_max_merged_tokens: models.vision_max_merged_tokens,
            speculative: SpeculativeBackend::None,
            proposal_head: ProposalHead::Full,
            rope_yarn_factor: 1.0,
            lossless: false,
            reference: false,
            reference_kv: KvCacheStorage::BFloat16,
            expert_a4_activations: false,
            expert_a16_activations: false,
            a16_activations: false,
            a8_dense: false,
            stream_experts: false,
            resident_experts: false,
            expert_csf: false,
            draft_model: None,
            lora: None,
            loop_adapter: None,
            loop_passes: 0,
            loop_cd_omega: 0.0,
            loop_default_passes: 0,
            loop_prompt_split: false,
            ablate: None,
            proposal_head_screen: false,
            lm_head_screen: false,
            screened_lm_head: false,
            embedding_host: models.force_embedding_host,
            mtp_expert_pool: false,
            pack_bf16: false,
            hc_q8_repack: false,
            prompt_q8: false,
            q8_weights: false,
            beacon_adapter: None,
            beacon_interval: 1024,
            beacon_ratio: 0,
            kv_sink_tokens: 0,
            kv_window_tokens: 0,
        }
    }
}

impl LoadOptions {
    pub const fn speculative_enabled(&self) -> bool {
        !matches!(self.speculative, SpeculativeBackend::None)
    }

    pub const fn masked_draft(&self) -> bool {
        is_masked_draft_backend(self.speculative)
    }

    pub const fn speculative_component(&self) -> &'static str {
        match self.speculative {
            SpeculativeBackend::None => "",
            SpeculativeBackend::Mtp => "mtp",
            SpeculativeBackend::DFlash => "dflash",
            SpeculativeBackend::DFlash2 => "dflash2",
            SpeculativeBackend::DSpark => "dspark",
            SpeculativeBackend::DSpine => "dspine",
        }
    }
}

pub const fn is_masked_draft_backend(backend: SpeculativeBackend) -> bool {
    matches!(
        backend,
        SpeculativeBackend::DFlash | SpeculativeBackend::DFlash2 | SpeculativeBackend::DSpine
    )
}

pub const fn is_sparse_draft_backend(backend: SpeculativeBackend) -> bool {
    matches!(
        backend,
        SpeculativeBackend::DFlash2 | SpeculativeBackend::DSpine
    )
}

pub const fn resolve_vision_offload(mode: VisionOffload, arch: Architecture) -> bool {
    matches!(mode, VisionOffload::On)
        || (matches!(mode, VisionOffload::Auto) && matches!(arch, Architecture::Qwen4))
}
