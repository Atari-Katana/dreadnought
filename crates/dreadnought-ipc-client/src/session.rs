#[cfg(unix)]
use crate::pool::BureauIpcClient;
#[cfg(unix)]
use crate::protocol::{CompletedTurn, IpcGenerateRequest, Result};

/// Stateful token-ID ledger for a Bureau agent (or forked sub-agent swarm) that guarantees
/// 100% deterministic `dreadnought-radix` KV prefix cache hits across multi-turn chains.
#[cfg(unix)]
#[derive(Clone, Debug)]
pub struct AgentTurnSession {
    pub agent_role: String,
    token_ledger: Vec<u32>,
    temperature: f32,
    stop_token_ids: Vec<u32>,
}

#[cfg(unix)]
impl AgentTurnSession {
    pub fn new(agent_role: impl Into<String>, system_prefix_tokens: Vec<u32>) -> Self {
        Self {
            agent_role: agent_role.into(),
            token_ledger: system_prefix_tokens,
            temperature: 0.0,
            stop_token_ids: Vec::new(),
        }
    }

    pub fn with_sampling(mut self, temperature: f32, stop_token_ids: Vec<u32>) -> Self {
        self.temperature = temperature.max(0.0);
        self.stop_token_ids = stop_token_ids;
        self
    }

    #[inline]
    pub fn token_ledger(&self) -> &[u32] {
        &self.token_ledger
    }

    pub fn append_context_tokens(&mut self, tokens: &[u32]) {
        self.token_ledger.extend_from_slice(tokens);
    }

    pub fn fork_subagent(&self, child_role: impl Into<String>) -> Self {
        Self {
            agent_role: child_role.into(),
            token_ledger: self.token_ledger.clone(),
            temperature: self.temperature,
            stop_token_ids: self.stop_token_ids.clone(),
        }
    }

    pub async fn step_streaming<F>(
        &mut self,
        client: &BureauIpcClient,
        max_new_tokens: usize,
        mut on_delta: F,
    ) -> Result<CompletedTurn>
    where
        F: FnMut(&[u32], &str),
    {
        let req = IpcGenerateRequest::from_tokens(self.token_ledger.clone(), max_new_tokens)
            .with_temperature(self.temperature)
            .with_stop_tokens(self.stop_token_ids.clone());
        let mut stream = client.stream_generate(&req).await?;
        let mut seq_id = 0u64;
        let mut emitted_token_ids = Vec::with_capacity(max_new_tokens);
        let mut emitted_text = String::new();
        let mut finish_reason = None;
        let mut ipc_frames_received = 0usize;

        while let Some(chunk) = stream.next_chunk().await? {
            seq_id = chunk.seq_id;
            ipc_frames_received += 1;
            on_delta(&chunk.token_ids, &chunk.text);
            emitted_token_ids.extend_from_slice(&chunk.token_ids);
            emitted_text.push_str(&chunk.text);
            if chunk.finish_reason.is_some() {
                finish_reason = chunk.finish_reason;
            }
        }
        self.token_ledger.extend_from_slice(&emitted_token_ids);
        Ok(CompletedTurn {
            seq_id,
            emitted_token_ids,
            emitted_text,
            finish_reason,
            ipc_frames_received,
        })
    }

    /// Runs a schema-constrained tool-call turn, preserving exact emitted token IDs (including
    /// jump-forward JSON key tokens) inside `self.token_ledger` for downstream RadixAttention hits.
    pub async fn step_structured<T: serde::de::DeserializeOwned>(
        &mut self,
        client: &BureauIpcClient,
        max_new_tokens: usize,
        schema: serde_json::Value,
    ) -> Result<(T, CompletedTurn)> {
        let req = IpcGenerateRequest::from_tokens(self.token_ledger.clone(), max_new_tokens)
            .with_temperature(self.temperature)
            .with_stop_tokens(self.stop_token_ids.clone())
            .with_json_schema(schema);
        let turn = client.complete(&req).await?;
        self.token_ledger.extend_from_slice(&turn.emitted_token_ids);
        let parsed: T = serde_json::from_str(&turn.emitted_text)?;
        Ok((parsed, turn))
    }
}
