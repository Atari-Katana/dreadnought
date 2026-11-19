use crate::fsm::{CompressedFsm, GrammarCursor};
use crossbeam_channel::Sender;
use dreadnought_core::BlockTable;
use dreadnought_radix::PrefixLease;
use smallvec::SmallVec;
use std::sync::Arc;

pub type SeqId = u64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FinishReason {
    MaxTokens,
    StopToken,
    GrammarTerminal,
    Aborted,
}

#[derive(Clone, Debug)]
pub struct TokenDelta {
    pub seq_id: SeqId,
    pub new_tokens: SmallVec<[u32; 8]>,
    pub finish_reason: Option<FinishReason>,
}

#[derive(Clone, Debug)]
pub struct SamplingParams {
    pub max_new_tokens: usize,
    pub temperature: f32,
    pub stop_token_ids: SmallVec<[u32; 4]>,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            max_new_tokens: 256,
            temperature: 0.0,
            stop_token_ids: SmallVec::new(),
        }
    }
}

/// Ingress payload submitted from `dreadnought-server` (Axum SSE or Unix domain socket).
pub struct InferenceRequest {
    pub seq_id: SeqId,
    pub prompt_tokens: Vec<u32>,
    pub sampling: SamplingParams,
    pub grammar: Option<Arc<CompressedFsm>>,
    pub response_tx: Sender<TokenDelta>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SequenceStage {
    Prefill,
    Decode,
    Finished(FinishReason),
}

/// Internal per-request control block owned exclusively by `ContinuousBatcher`.
pub(crate) struct SequenceState {
    pub seq_id: SeqId,
    /// Full token trajectory (prompt + generated + jump-forward tokens).
    pub tokens: Vec<u32>,
    pub prompt_len: usize,
    /// Number of tokens whose KV projections have already been computed or matched from RadixCache.
    pub kv_computed_len: usize,
    /// Working physical KV page table (`ceil(kv_target / tokens_per_page)` pages).
    pub block_table: BlockTable,
    /// RAII lock keeping shared RadixTree ancestor pages immune to LRU eviction during flight.
    pub prefix_lease: Option<PrefixLease>,
    pub sampling: SamplingParams,
    pub grammar: Option<GrammarCursor>,
    /// Tokens injected via FSM jump-forward that still need KV prefill catch-up before next decode.
    pub pending_jump_kv: usize,
    pub stage: SequenceStage,
    pub response_tx: Sender<TokenDelta>,
}

impl SequenceState {
    #[inline]
    pub fn generated_len(&self) -> usize {
        self.tokens.len().saturating_sub(self.prompt_len)
    }

    #[inline]
    pub fn uncomputed_tokens(&self) -> usize {
        self.tokens.len().saturating_sub(self.kv_computed_len)
    }
}
