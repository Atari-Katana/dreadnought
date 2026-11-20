use crate::model_runner::LlamaQwenModelRunner;
use dreadnought_core::{EnginePolicy, EngineState};
use dreadnought_rsi::{SandboxReplayRunner, TraceReplaySample, WorkloadTrace};
use dreadnought_speculate::{SpecDecodeRequest, SpeculativeDecodeEngine};
use smallvec::SmallVec;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;
use tokio_util::sync::CancellationToken;

const SANDBOX_PRNG_SEED: u64 = 0xD8EA_D100_2026_u64;

/// RAII cleanup guard ensuring temporary sandbox `BlockTable` allocations on BOTH Target and Draft
/// `KvSlabAllocator` arenas are freed even on early preemption or error return.
struct SandboxSeqGuard<'a> {
    seq_id: u64,
    target: &'a LlamaQwenModelRunner,
    draft: &'a LlamaQwenModelRunner,
}

impl<'a> Drop for SandboxSeqGuard<'a> {
    fn drop(&mut self) {
        let _ = self.target.release_sequence(self.seq_id);
        let _ = self.draft.release_sequence(self.seq_id);
    }
}

type LogitPerturbationHook = Arc<dyn Fn(&EnginePolicy, &mut [f32]) + Send + Sync>;

/// Production Stage 4 RSI `SandboxReplayRunner` benchmarking real wall-clock tokens/sec and
/// verifying live target-model logit parity (<= 1e-3) across `LlamaQwenModelRunner`
/// and `SpeculativeDecodeEngine`.
pub struct LiveModelSandboxReplayRunner {
    target_runner: Arc<LlamaQwenModelRunner>,
    draft_runner: Arc<LlamaQwenModelRunner>,
    sandbox_seq_counter: AtomicU64,
    logit_perturbation_hook: Option<LogitPerturbationHook>,
}

impl LiveModelSandboxReplayRunner {
    pub fn new(
        target_runner: Arc<LlamaQwenModelRunner>,
        draft_runner: Arc<LlamaQwenModelRunner>,
    ) -> Self {
        Self {
            target_runner,
            draft_runner,
            sandbox_seq_counter: AtomicU64::new(0x4000_0000_0000_0000),
            logit_perturbation_hook: None,
        }
    }

    pub fn with_kernel_logit_hook<F>(mut self, hook: F) -> Self
    where
        F: Fn(&EnginePolicy, &mut [f32]) + Send + Sync + 'static,
    {
        self.logit_perturbation_hook = Some(Arc::new(hook));
        self
    }

    /// Helper for `dreadnought-server` (`ObserverNode`) to build a ground-truth `WorkloadTrace`
    /// with authentic top-K `golden_logit_anchors` directly from the generation-0 Target model.
    pub fn capture_golden_trace(
        &self,
        trace_id: u64,
        prompt_tokens: Vec<u32>,
        target_decode_steps: usize,
        observed_alpha: f32,
    ) -> Result<WorkloadTrace, &'static str> {
        if prompt_tokens.is_empty() {
            return Err("cannot capture golden trace from empty prompt");
        }
        let seq_id = self.sandbox_seq_counter.fetch_add(1, Ordering::Relaxed);
        let _guard = SandboxSeqGuard {
            seq_id,
            target: &self.target_runner,
            draft: &self.draft_runner,
        };
        let logits = self
            .target_runner
            .prefill_sequence(seq_id, &prompt_tokens, 0)
            .map_err(|_| "target prefill failed while capturing golden trace")?;
        let anchors = top_k_logit_anchors(&logits, 8);
        Ok(WorkloadTrace {
            trace_id,
            prompt_tokens,
            target_decode_steps: target_decode_steps.max(4),
            observed_alpha,
            golden_logit_anchors: anchors,
        })
    }
}

impl SandboxReplayRunner for LiveModelSandboxReplayRunner {
    fn replay_trace(
        &self,
        policy: &EnginePolicy,
        trace: &WorkloadTrace,
        cancel: &CancellationToken,
    ) -> Result<TraceReplaySample, &'static str> {
        if cancel.is_cancelled() {
            return Err("preempted");
        }
        if trace.prompt_tokens.is_empty() {
            return Err("empty workload trace prompt");
        }
        let seq_id = self.sandbox_seq_counter.fetch_add(1, Ordering::Relaxed);
        let _guard = SandboxSeqGuard {
            seq_id,
            target: &self.target_runner,
            draft: &self.draft_runner,
        };

        let sandbox_state = Arc::new(EngineState::new(policy.clone()));
        let spec_engine = SpeculativeDecodeEngine::new(
            self.draft_runner.clone(),
            self.target_runner.clone(),
            sandbox_state,
            SANDBOX_PRNG_SEED,
        );
        let chunk_budget = policy.kernels.prefill_chunk_tokens.clamp(1, 2048);
        let prompt = &trace.prompt_tokens;
        let t_start = Instant::now();

        let mut cursor = 0usize;
        let mut prefill_final_logits = Vec::new();
        while cursor < prompt.len() {
            if cancel.is_cancelled() {
                return Err("preempted");
            }
            let chunk_len = (prompt.len() - cursor).min(chunk_budget);
            let slice = &prompt[cursor..cursor + chunk_len];
            let t_logits = self
                .target_runner
                .prefill_sequence(seq_id, slice, cursor as u32)
                .map_err(|_| "sandbox target prefill OOM or shape error")?;
            let _ = self
                .draft_runner
                .prefill_sequence(seq_id, slice, cursor as u32)
                .map_err(|_| "sandbox draft prefill OOM or shape error")?;
            if cursor + chunk_len == prompt.len() {
                prefill_final_logits = t_logits;
            }
            cursor += chunk_len;
        }

        if let Some(ref hook) = self.logit_perturbation_hook {
            hook(policy, &mut prefill_final_logits);
        }

        let mut candidate_logit_anchors: SmallVec<[(u32, f32); 16]> =
            SmallVec::with_capacity(trace.golden_logit_anchors.len());
        for &(anchor_tok, _gold_val) in &trace.golden_logit_anchors {
            let idx = anchor_tok as usize;
            let val = prefill_final_logits
                .get(idx)
                .copied()
                .ok_or("anchor token ID exceeds target model vocab_size")?;
            candidate_logit_anchors.push((anchor_tok, val));
        }

        let first_tok = argmax_f32(&prefill_final_logits);
        let mut generated_tokens: Vec<u32> = Vec::with_capacity(trace.target_decode_steps + 8);
        generated_tokens.push(first_tok);
        let mut prefix_kv_len = prompt.len() as u32;
        let target_gen_count = trace.target_decode_steps.max(1);

        while generated_tokens.len() < target_gen_count {
            if cancel.is_cancelled() {
                return Err("preempted");
            }
            let root_tok = *generated_tokens.last().unwrap();
            let step_out = spec_engine
                .step_decode_batch(&[SpecDecodeRequest {
                    seq_id,
                    root_token_id: root_tok,
                    prefix_kv_len,
                    temperature: 0.0,
                    bitmask: None,
                }])
                .map_err(|_| "sandbox speculative decode step failed")?;
            let emitted = &step_out[0].emitted_tokens;
            if emitted.is_empty() {
                break;
            }
            let mut draft_catchup: SmallVec<[u32; 8]> = SmallVec::new();
            draft_catchup.push(root_tok);
            if emitted.len() > 1 {
                draft_catchup.extend_from_slice(&emitted[..emitted.len() - 1]);
            }
            self.draft_runner
                .prefill_sequence(seq_id, &draft_catchup, prefix_kv_len)
                .map_err(|_| "sandbox draft KV catchup failed")?;
            prefix_kv_len += emitted.len() as u32;
            generated_tokens.extend_from_slice(emitted);
        }

        let elapsed_secs = t_start.elapsed().as_secs_f64().max(1e-9);
        let total_processed_tokens = (generated_tokens.len() as f64) + (prompt.len() as f64 * 0.15);
        let measured_tps = total_processed_tokens / elapsed_secs;

        Ok(TraceReplaySample {
            measured_tps,
            candidate_logit_anchors,
        })
    }
}

fn top_k_logit_anchors(logits: &[f32], k: usize) -> SmallVec<[(u32, f32); 16]> {
    let mut indexed: Vec<(u32, f32)> = logits
        .iter()
        .copied()
        .enumerate()
        .map(|(i, v)| (i as u32, v))
        .collect();
    indexed.sort_by(|a, b| b.1.total_cmp(&a.1));
    indexed.truncate(k.min(16));
    SmallVec::from_slice(&indexed)
}

fn argmax_f32(logits: &[f32]) -> u32 {
    logits
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map(|(i, _)| i as u32)
        .unwrap_or(0)
}
