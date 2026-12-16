//! Runtime public contracts, Engine options, plans, and request/result records
//! (`include/infernix/types.h` & `src/runtime/contract/`).

use std::path::PathBuf;
use std::sync::Arc;

use infernix_core::kv_format::KvCacheStorage;
use infernix_models::load_options::{
    EnginePurpose, ProposalHead, SpeculativeBackend, VisionOffload,
};
use infernix_models::registry::Architecture;
use infernix_text::grammar::CompiledGrammar;
use infernix_text::tokenizer::Tokenizer;
use serde::{Deserialize, Serialize};

pub use crate::fast_paths::FastPath;

pub const MAX_CONCURRENCY: u32 = 8;
pub const MAX_EXPLICIT_MARKERS: usize = 4;
pub const DEFAULT_RAM_FREE_BYTES: u64 = 4u64 << 30;
pub const DEFAULT_HYBRID_HOST_CACHE_BYTES: u64 = 8u64 << 30;
pub const DEFAULT_TOOL_CALL_HOLD_MS: u64 = 30_000;
pub const DEFAULT_NEXT_TURN_QUIET_MS: u64 = 150;
pub const DEFAULT_SERVICE_QUANTUM_NS: u64 = 30_000_000_000;

/// Logit precision returned by the vocabulary head.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum LogitsDtype {
    #[default]
    Fp32,
    Bf16,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum KvCapacityMode {
    #[default]
    Explicit,
    Automatic,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvCapacityPolicy {
    pub mode: KvCapacityMode,
    pub explicit_tokens: u32,
}

impl Default for KvCapacityPolicy {
    fn default() -> Self {
        Self::explicit_capacity(2048)
    }
}

impl KvCapacityPolicy {
    pub const fn explicit_capacity(tokens: u32) -> Self {
        Self {
            mode: KvCapacityMode::Explicit,
            explicit_tokens: tokens,
        }
    }

    pub const fn automatic() -> Self {
        Self {
            mode: KvCapacityMode::Automatic,
            explicit_tokens: 0,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct SpeculativeOptions {
    pub backend: SpeculativeBackend,
    pub backend_auto: bool,
    pub draft_tokens: u32,
    pub draft_tokens_auto: bool,
    pub proposal_head: ProposalHead,
    pub draft_model: Option<PathBuf>,
    pub ngram_draft_tokens: u32,
    pub ngram_min_match: u32,
}

impl Default for SpeculativeOptions {
    fn default() -> Self {
        let rt = &infernix_core::tuning::active_tuning().runtime;
        let (backend, backend_auto) = match rt.spec_backend.as_str() {
            "auto" => (SpeculativeBackend::None, true),
            "mtp" => (SpeculativeBackend::Mtp, false),
            "dflash" => (SpeculativeBackend::DFlash, false),
            "dflash2" => (SpeculativeBackend::DFlash2, false),
            "dspark" => (SpeculativeBackend::DSpark, false),
            "dspine" => (SpeculativeBackend::DSpine, false),
            _ => (SpeculativeBackend::None, false),
        };
        Self {
            backend,
            backend_auto,
            draft_tokens: rt.spec_draft_tokens,
            draft_tokens_auto: false,
            proposal_head: ProposalHead::Full,
            draft_model: None,
            ngram_draft_tokens: rt.spec_ngram_draft_tokens,
            ngram_min_match: rt.spec_ngram_min_match,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum SamplingMode {
    #[default]
    Default,
    Thinking,
    Coding,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SamplingPreset {
    pub temperature: f32,
    pub top_k: i32,
    pub top_p: f32,
    pub min_p: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
}

impl Default for SamplingPreset {
    fn default() -> Self {
        let rt = &infernix_core::tuning::active_tuning().runtime;
        Self {
            temperature: rt.sampling_default_temp,
            top_k: rt.sampling_default_top_k,
            top_p: rt.sampling_default_top_p,
            min_p: 0.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct ModelSamplingDefaults {
    pub standard: SamplingPreset,
    pub thinking: SamplingPreset,
    pub coding: SamplingPreset,
    pub full_vocabulary: bool,
}

impl ModelSamplingDefaults {
    pub const fn for_mode(self, mode: SamplingMode) -> SamplingPreset {
        match mode {
            SamplingMode::Default => self.standard,
            SamplingMode::Thinking => self.thinking,
            SamplingMode::Coding => self.coding,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct SamplingOverrides {
    pub temperature: Option<f32>,
    pub top_k: Option<i32>,
    pub top_p: Option<f32>,
    pub min_p: Option<f32>,
    pub presence_penalty: Option<f32>,
    pub frequency_penalty: Option<f32>,
    pub seed: Option<u64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ResolvedSamplingParameters {
    pub temperature: f32,
    pub top_k: i32,
    pub top_p: f32,
    pub min_p: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub seed: u64,
    pub gumbel_max: bool,
    pub logits_dtype: LogitsDtype,
}

impl Default for ResolvedSamplingParameters {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_k: 20,
            top_p: 1.0,
            min_p: 0.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            seed: 0,
            gumbel_max: false,
            logits_dtype: LogitsDtype::Fp32,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ReasoningBan {
    pub close: i32,
    pub ends: [i32; 2],
    pub withheld: i32,
}

impl ReasoningBan {
    pub const fn inactive() -> Self {
        Self {
            close: -1,
            ends: [-1, -1],
            withheld: -1,
        }
    }
    pub const fn active(self) -> bool {
        self.close >= 0
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct StopPolicy {
    pub eos_tokens: Vec<i32>,
    pub stop_sequences: Vec<Vec<i32>>,
    pub ignore_eos: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum FinishReason {
    #[default]
    None,
    Stop,
    Length,
    Cancelled,
    ToolCalls,
    Error,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BeaconPolicy {
    pub adapter_path: Option<PathBuf>,
    pub interval: usize,
    pub ratio: usize,
    pub kv_sink_tokens: usize,
    pub kv_window_tokens: usize,
}

impl Default for BeaconPolicy {
    fn default() -> Self {
        Self {
            adapter_path: None,
            interval: 1024,
            ratio: 0,
            kv_sink_tokens: 0,
            kv_window_tokens: 0,
        }
    }
}

#[derive(Debug, Clone)]
pub struct EngineOptions {
    pub artifact_path: PathBuf,
    pub device_ordinal: i32,
    pub purpose: EnginePurpose,
    pub concurrency: u32,
    pub decision_lanes: u32,
    pub max_queued: usize,
    pub prefill_chunk_size: usize,
    pub kv_capacity: KvCapacityPolicy,
    pub kv_format: KvCacheStorage,
    pub max_context_tokens: Option<u32>,
    pub ram_free_bytes: u64,
    pub host_cache_bytes: u64,
    pub prefix_cache_file: Option<PathBuf>,
    pub ssd_cache_dir: Option<PathBuf>,
    pub speculative: SpeculativeOptions,
    pub fast_paths: Vec<FastPath>,
    pub reproducible: bool,
    pub logits_dtype: LogitsDtype,
    pub lora: Option<PathBuf>,
    pub ablate: Option<PathBuf>,
    pub apply_ablate_default: bool,
    pub vision: VisionOffload,
    pub beacon: BeaconPolicy,
}

impl Default for EngineOptions {
    fn default() -> Self {
        let rt = &infernix_core::tuning::active_tuning().runtime;
        let kv_format = KvCacheStorage::parse_cli_name(&rt.default_kv_format)
            .unwrap_or(KvCacheStorage::BFloat16);
        let logits_dtype = if rt.default_logits_dtype.eq_ignore_ascii_case("bf16") {
            LogitsDtype::Bf16
        } else {
            LogitsDtype::Fp32
        };
        let fast_paths = rt
            .fast_paths
            .iter()
            .filter_map(|s| FastPath::parse(s))
            .collect();
        Self {
            artifact_path: PathBuf::new(),
            device_ordinal: 0,
            purpose: EnginePurpose::Generation,
            concurrency: rt.concurrency,
            decision_lanes: rt.decision_lanes,
            max_queued: rt.max_queued,
            prefill_chunk_size: rt.prefill_chunk_size,
            kv_capacity: KvCapacityPolicy::explicit_capacity(2048),
            kv_format,
            max_context_tokens: None,
            ram_free_bytes: rt.ram_free_bytes,
            host_cache_bytes: rt.host_cache_bytes,
            prefix_cache_file: None,
            ssd_cache_dir: None,
            speculative: SpeculativeOptions::default(),
            fast_paths,
            reproducible: false,
            logits_dtype,
            lora: None,
            ablate: None,
            apply_ablate_default: false,
            vision: VisionOffload::Auto,
            beacon: BeaconPolicy::default(),
        }
    }
}

#[derive(Clone)]
pub struct GenerationRequest {
    pub prompt_tokens: Vec<i32>,
    pub max_tokens: u32,
    pub sampling: ResolvedSamplingParameters,
    pub stop: StopPolicy,
    pub decision: bool,
    pub allow_prefix_reuse: bool,
    pub apply_ablate: Option<bool>,
    pub tokenizer: Option<Arc<Tokenizer>>,
    pub compiled_grammar: Option<Arc<CompiledGrammar>>,
    pub reasoning_ban: ReasoningBan,
    pub beacon_ratio: Option<usize>,
    pub kv_sink_tokens: Option<usize>,
    pub kv_window_tokens: Option<usize>,
}

impl GenerationRequest {
    pub fn greedy(prompt_tokens: Vec<i32>, max_tokens: u32) -> Self {
        Self {
            prompt_tokens,
            max_tokens,
            sampling: ResolvedSamplingParameters::default(),
            stop: StopPolicy::default(),
            decision: false,
            allow_prefix_reuse: true,
            apply_ablate: None,
            tokenizer: None,
            compiled_grammar: None,
            reasoning_ban: ReasoningBan::inactive(),
            beacon_ratio: None,
            kv_sink_tokens: None,
            kv_window_tokens: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct GenerationTokenEvent {
    pub token_id: i32,
    pub logprob: f32,
    pub step_index: u32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct GenerationResult {
    pub tokens: Vec<i32>,
    pub logprobs: Vec<f32>,
    pub finish_reason: FinishReason,
    pub prompt_tokens: u32,
    pub cached_prefix_tokens: u32,
    pub completion_tokens: u32,
    pub spec_proposed_tokens: u32,
    pub spec_accepted_tokens: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ScoreOptions {
    pub apply_ablate: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ScoreResult {
    pub token_logprobs: Vec<f64>,
    pub mean_nll: f64,
    pub perplexity: f64,
    pub scored_tokens: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct RuntimeStats {
    pub admitted_requests: u64,
    pub completed_requests: u64,
    pub cancelled_requests: u64,
    pub preempted_requests: u64,
    pub prefix_cache_hits: u64,
    pub prefix_cache_misses: u64,
    pub cached_prompt_tokens_reused: u64,
    pub spec_proposed_tokens: u64,
    pub spec_accepted_tokens: u64,
    pub beacon_compressed_tokens: u64,
    pub kv_evictions: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct KvCapacityResolution {
    pub mode: KvCapacityMode,
    pub main_page_groups: u32,
    pub maximum_main_page_groups: u32,
    pub resolved_tokens: u32,
    pub minimum_runtime_reservation_bytes: usize,
    pub bytes_per_additional_main_page_group: usize,
    pub runtime_reservation_bytes: usize,
    pub available_after_weights_bytes: usize,
    pub automatic_headroom_bytes: usize,
    pub planned_slack_bytes: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct EnginePlanGpu {
    pub name: String,
    pub total_bytes: u64,
    pub free_bytes: u64,
    pub budget_bytes: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct EnginePlanVram {
    pub weights_bytes: u64,
    pub draft_screen_bytes: Option<u64>,
    pub adapter_bytes: Option<u64>,
    pub minimum_reservation_bytes: usize,
    pub bytes_per_page_group: usize,
    pub page_group_tokens: u32,
    pub kv_tokens: u32,
    pub headroom_bytes: usize,
    pub planned_bytes: u64,
    pub left_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct EnginePlanRam {
    pub total_bytes: u64,
    pub available_bytes: u64,
    pub ram_free_bytes: u64,
    pub planned_bytes: u64,
    pub left_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct EnginePlan {
    pub arch: Option<String>,
    pub fits: bool,
    pub error: Option<String>,
    pub gpu: EnginePlanGpu,
    pub vram: EnginePlanVram,
    pub ram: EnginePlanRam,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelMetadata {
    pub arch: Architecture,
    pub vocab_size: usize,
    pub max_position_embeddings: u32,
    pub eos_token_id: Option<i32>,
    pub weights_bytes: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct SlotSnapshot {
    pub lane: u32,
    pub busy: bool,
    pub request_id: Option<u64>,
    pub decision: bool,
    pub prefill_remaining: u32,
    pub generated_tokens: u32,
}
