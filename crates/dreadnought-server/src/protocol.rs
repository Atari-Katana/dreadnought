pub use dreadnought_core::TokenizerCodec;
use dreadnought_core::EnginePolicy;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

/// OpenAI `/v1/chat/completions` compatible request payload.
#[derive(Clone, Debug, Deserialize)]
pub struct ChatCompletionRequest {
    #[serde(default = "default_model_name")]
    pub model: String,
    pub messages: Vec<ChatMessage>,
    #[serde(default = "default_max_tokens")]
    pub max_tokens: usize,
    #[serde(default)]
    pub temperature: f32,
    #[serde(default)]
    pub stream: bool,
    #[serde(default)]
    pub stop_token_ids: Vec<u32>,
    #[serde(default)]
    pub json_schema: Option<serde_json::Value>,
}

/// SGLang `/generate` & Unix Socket IPC request payload (accepts raw `input_ids` or `text`).
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct SglangGenerateRequest {
    #[serde(default)]
    pub text: Option<String>,
    #[serde(default)]
    pub input_ids: Option<Vec<u32>>,
    #[serde(default = "default_max_tokens")]
    pub max_new_tokens: usize,
    #[serde(default)]
    pub temperature: f32,
    #[serde(default)]
    pub stop_token_ids: Vec<u32>,
    #[serde(default)]
    pub stream: bool,
    #[serde(default)]
    pub json_schema: Option<serde_json::Value>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SglangGenerateChunk {
    pub seq_id: u64,
    pub token_ids: Vec<u32>,
    pub text: String,
    pub finish_reason: Option<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct OpenAiChatChunk {
    pub id: String,
    pub object: &'static str,
    pub created: u64,
    pub model: String,
    pub choices: Vec<OpenAiStreamChoice>,
}

#[derive(Clone, Debug, Serialize)]
pub struct OpenAiStreamChoice {
    pub index: usize,
    pub delta: OpenAiDelta,
    pub finish_reason: Option<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct OpenAiDelta {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct OpenAiChatResponse {
    pub id: String,
    pub object: &'static str,
    pub created: u64,
    pub model: String,
    pub choices: Vec<OpenAiFullChoice>,
    pub usage: OpenAiUsage,
}

#[derive(Clone, Debug, Serialize)]
pub struct OpenAiFullChoice {
    pub index: usize,
    pub message: ChatMessageOut,
    pub finish_reason: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct ChatMessageOut {
    pub role: &'static str,
    pub content: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct OpenAiUsage {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub total_tokens: usize,
}

/// Live Dreadnought 1.0 introspection snapshot (`/v1/dreadnought/telemetry`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TelemetrySnapshot {
    pub active_policy: EnginePolicy,
    pub in_flight_requests: usize,
    pub idle_seconds: f64,
    pub kv_free_pages: usize,
    pub kv_utilization_ratio: f32,
    pub radix_cached_pages: usize,
    #[serde(default)]
    pub radix_hit_rate: f64,
    pub speculative_mean_tokens_per_step: f64,
    pub speculative_alpha: f64,
    pub autotune_cached_buckets: usize,
    pub autotune_pending_misses: usize,
    #[serde(default)]
    pub fsm_cache_entries: usize,
    #[serde(default)]
    pub fsm_cache_hits: u64,
    pub warden_cycles_completed: u64,
    pub warden_cycles_preempted: u64,
    #[serde(default)]
    pub warden_engram_pages_warmed: u64,
    pub warden_pages_compacted: u64,
    pub warden_buckets_autotuned: u64,
    pub warden_rsi_promotions: u64,
}

fn default_model_name() -> String {
    "dreadnought-1.0".to_string()
}

fn default_max_tokens() -> usize {
    256
}

/// Zero-dependency reversible UTF-8 byte-token codec (tokens `0..256` = raw UTF-8 bytes)
/// so Dreadnought boots, streams valid text, and passes integration tests before external vocab files load.
pub struct ByteLevelTokenizer {
    vocab_size: usize,
}

impl ByteLevelTokenizer {
    pub fn new(vocab_size: usize) -> Self {
        Self {
            vocab_size: vocab_size.max(256),
        }
    }
}

impl TokenizerCodec for ByteLevelTokenizer {
    fn encode(&self, text: &str) -> Vec<u32> {
        let mut out: Vec<u32> = text.as_bytes().iter().map(|&b| b as u32).collect();
        if out.is_empty() {
            out.push(32);
        }
        out
    }

    fn decode(&self, tokens: &[u32]) -> String {
        let mut bytes = Vec::with_capacity(tokens.len());
        self.decode_to_bytes(tokens, true, &mut bytes);
        String::from_utf8(bytes)
            .unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned())
    }

    fn decode_to_bytes(&self, tokens: &[u32], _skip_special: bool, out: &mut Vec<u8>) {
        out.reserve(tokens.len());
        for &t in tokens {
            out.push(if t < 256 { t as u8 } else { b'?' });
        }
    }

    fn vocab_size(&self) -> usize {
        self.vocab_size
    }
}
