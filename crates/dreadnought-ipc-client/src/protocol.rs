use serde::{Deserialize, Serialize};
use smallvec::SmallVec;
use thiserror::Error;

/// Maximum single IPC frame size (16 MiB, matching `dreadnought-server/src/ipc.rs`).
pub const MAX_IPC_FRAME_BYTES: usize = 16 * 1024 * 1024;

#[derive(Debug, Error)]
pub enum BureauIpcError {
    #[error("Unix socket I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("Wire JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("Frame length {0} exceeds 16 MiB protocol limit")]
    FrameTooLarge(usize),
    #[error("Request must supply either non-empty `input_ids` or `text`")]
    EmptyPrompt,
    #[error("Concurrency semaphore closed")]
    ClientClosed,
}

pub type Result<T> = std::result::Result<T, BureauIpcError>;

/// Outbound wire payload matching `dreadnought_server::protocol::SglangGenerateRequest`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct IpcGenerateRequest {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub input_ids: Option<Vec<u32>>,
    pub max_new_tokens: usize,
    pub temperature: f32,
    pub stop_token_ids: Vec<u32>,
    pub stream: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub json_schema: Option<serde_json::Value>,
}

impl IpcGenerateRequest {
    pub fn from_tokens(input_ids: Vec<u32>, max_new_tokens: usize) -> Self {
        Self {
            text: None,
            input_ids: Some(input_ids),
            max_new_tokens: max_new_tokens.max(1),
            temperature: 0.0,
            stop_token_ids: Vec::new(),
            stream: true,
            json_schema: None,
        }
    }

    pub fn from_text(text: impl Into<String>, max_new_tokens: usize) -> Self {
        Self {
            text: Some(text.into()),
            input_ids: None,
            max_new_tokens: max_new_tokens.max(1),
            temperature: 0.0,
            stop_token_ids: Vec::new(),
            stream: true,
            json_schema: None,
        }
    }

    pub fn with_temperature(mut self, temperature: f32) -> Self {
        self.temperature = temperature.max(0.0);
        self
    }

    pub fn with_stop_tokens(mut self, stop_ids: impl Into<Vec<u32>>) -> Self {
        self.stop_token_ids = stop_ids.into();
        self
    }

    /// Constrains Dreadnought's sampler & jump-forward FSM to emit strictly valid JSON matching `schema`.
    pub fn with_json_schema(mut self, schema: serde_json::Value) -> Self {
        self.json_schema = Some(schema);
        self
    }

    pub fn validate(&self) -> Result<()> {
        let has_ids = self.input_ids.as_ref().is_some_and(|v| !v.is_empty());
        let has_txt = self.text.as_ref().is_some_and(|s| !s.is_empty());
        if !has_ids && !has_txt {
            return Err(BureauIpcError::EmptyPrompt);
        }
        Ok(())
    }
}

/// Inbound streamed delta frame matching `dreadnought_server::protocol::SglangGenerateChunk`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct IpcTokenChunk {
    pub seq_id: u64,
    pub token_ids: SmallVec<[u32; 8]>,
    pub text: String,
    pub finish_reason: Option<String>,
}

/// Aggregated result for non-streaming sub-agent calls (`complete()`).
#[derive(Clone, Debug)]
pub struct CompletedTurn {
    pub seq_id: u64,
    pub emitted_token_ids: Vec<u32>,
    pub emitted_text: String,
    pub finish_reason: Option<String>,
    pub ipc_frames_received: usize,
}
