use crate::batch::{BatchOutput, BatchPlan, ScheduledKind, SequenceSliceMeta};
use crate::fsm::GrammarCursor;
use crate::request::{
    FinishReason, InferenceRequest, SeqId, SequenceStage, SequenceState, TokenDelta,
};
use ahash::AHashMap;
use dreadnought_core::{EngineState, Result};
use dreadnought_radix::RadixCache;
use smallvec::SmallVec;
use std::collections::VecDeque;
use std::sync::Arc;

#[derive(Clone, Copy, Debug)]
pub struct SchedulerConfig {
    pub max_running_seqs: usize,
    pub max_batch_tokens: usize,
    pub vocab_size: usize,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            max_running_seqs: 64,
            max_batch_tokens: 2048,
            vocab_size: 128_256,
        }
    }
}

pub struct ContinuousBatcher {
    config: SchedulerConfig,
    radix: RadixCache,
    engine_state: Arc<EngineState>,
    tokens_per_page: usize,
    waiting_queue: VecDeque<InferenceRequest>,
    active_decode: Vec<SeqId>,
    active_prefill: VecDeque<SeqId>,
    sequences: AHashMap<SeqId, SequenceState>,
    step_counter: u64,
}

impl ContinuousBatcher {
    pub fn new(
        config: SchedulerConfig,
        radix: RadixCache,
        engine_state: Arc<EngineState>,
    ) -> Self {
        let tokens_per_page = radix.slab().geometry().tokens_per_page;
        Self {
            config,
            radix,
            engine_state,
            tokens_per_page,
            waiting_queue: VecDeque::with_capacity(128),
            active_decode: Vec::with_capacity(config.max_running_seqs),
            active_prefill: VecDeque::with_capacity(config.max_running_seqs),
            sequences: AHashMap::with_capacity(config.max_running_seqs * 2),
            step_counter: 0,
        }
    }

    #[inline]
    pub fn has_pending_work(&self) -> bool {
        !self.waiting_queue.is_empty()
            || !self.active_decode.is_empty()
            || !self.active_prefill.is_empty()
    }

    #[inline]
    pub fn active_sequence_count(&self) -> usize {
        self.sequences.len()
    }

    /// Enqueues a new request and notifies `EngineState` (preempting the 180s Warden if idle).
    pub fn enqueue(&mut self, req: InferenceRequest) {
        self.engine_state.mark_request_start();
        self.waiting_queue.push_back(req);
    }

    /// Admits waiting requests by matching RadixAttention prefixes and retaining cached KV pages.
    fn admit_waiting(&mut self) -> Result<()> {
        while self.sequences.len() < self.config.max_running_seqs {
            let Some(req) = self.waiting_queue.pop_front() else {
                break;
            };
            let lease = self.radix.acquire_prefix(&req.prompt_tokens);
            let usable_cached_tokens = if lease.matched_token_len >= req.prompt_tokens.len()
                && !req.prompt_tokens.is_empty()
            {
                let trim_pages = (req.prompt_tokens.len() - 1) / self.tokens_per_page;
                trim_pages * self.tokens_per_page
            } else {
                lease.matched_token_len
            };
            let usable_pages = usable_cached_tokens / self.tokens_per_page;
            let mut working_table = dreadnought_core::BlockTable::with_capacity(usable_pages + 8);
            for &page_id in &lease.block_table[..usable_pages] {
                self.radix.slab().retain_page(page_id)?;
                working_table.push(page_id);
            }

            let mut grammar = req.grammar.map(GrammarCursor::new);
            let mut tokens = req.prompt_tokens;
            let prompt_len = tokens.len();

            let mut pending_jump_kv = 0usize;
            if let Some(ref mut g) = grammar {
                let forced = g.take_jump_forward();
                if !forced.is_empty() {
                    let _ = req.response_tx.send(TokenDelta {
                        seq_id: req.seq_id,
                        new_tokens: SmallVec::from_slice(&forced),
                        finish_reason: None,
                    });
                    pending_jump_kv = forced.len();
                    tokens.extend_from_slice(&forced);
                }
            }

            let seq_id = req.seq_id;
            let state = SequenceState {
                seq_id,
                tokens,
                prompt_len,
                kv_computed_len: usable_cached_tokens,
                block_table: working_table,
                prefix_lease: Some(lease),
                sampling: req.sampling,
                grammar,
                pending_jump_kv,
                stage: SequenceStage::Prefill,
                response_tx: req.response_tx,
            };
            self.sequences.insert(seq_id, state);
            self.active_prefill.push_back(seq_id);
        }
        Ok(())
    }

    /// Builds the next flattened `BatchPlan` into `plan` with zero heap allocations.
    pub fn build_next_batch(&mut self, plan: &mut BatchPlan) -> Result<()> {
        self.admit_waiting()?;
        self.step_counter += 1;
        let vocab_words = self.config.vocab_size.div_ceil(32);
        plan.clear_reuse(self.step_counter, vocab_words);
        if self.sequences.is_empty() {
            return Ok(());
        }

        let live_policy = self.engine_state.active_policy.load();
        let prefill_budget = live_policy
            .kernels
            .prefill_chunk_tokens
            .min(self.config.max_batch_tokens)
            .max(1);
        let mut remaining_tokens = self.config.max_batch_tokens;

        let tpp = self.tokens_per_page;

        // --- Pass 1: Decode Sequences ---
        for i in 0..self.active_decode.len() {
            if remaining_tokens == 0 {
                break;
            }
            let seq_id = self.active_decode[i];
            let Some(seq) = self.sequences.get_mut(&seq_id) else {
                continue;
            };
            let needed_tokens = seq.uncomputed_tokens();
            if needed_tokens == 0 || needed_tokens > remaining_tokens {
                continue;
            }
            Self::ensure_kv_pages_for(&self.radix, tpp, seq, seq.kv_computed_len + needed_tokens)?;
            let kind = if needed_tokens == 1 {
                ScheduledKind::DecodeStep
            } else {
                ScheduledKind::PrefillChunk {
                    is_last_chunk: true,
                }
            };
            Self::pack_sequence_slice(tpp, plan, seq, needed_tokens, kind, true);
            remaining_tokens -= needed_tokens;
        }

        // --- Pass 2: Chunked Prefill Sequences ---
        let mut chunk_budget = remaining_tokens.min(prefill_budget);
        let mut prefill_cursor = 0usize;
        while chunk_budget > 0 && prefill_cursor < self.active_prefill.len() {
            let seq_id = self.active_prefill[prefill_cursor];
            let Some(seq) = self.sequences.get_mut(&seq_id) else {
                prefill_cursor += 1;
                continue;
            };
            let uncomputed = seq.uncomputed_tokens();
            if uncomputed == 0 {
                prefill_cursor += 1;
                continue;
            }
            let chunk_len = uncomputed.min(chunk_budget);
            let is_last_chunk = chunk_len == uncomputed;
            let target_kv = seq.kv_computed_len + chunk_len;
            Self::ensure_kv_pages_for(&self.radix, tpp, seq, target_kv)?;
            Self::pack_sequence_slice(
                tpp,
                plan,
                seq,
                chunk_len,
                ScheduledKind::PrefillChunk { is_last_chunk },
                is_last_chunk,
            );
            chunk_budget -= chunk_len;
            if is_last_chunk {
                self.active_prefill.remove(prefill_cursor);
            } else {
                prefill_cursor += 1;
            }
        }
        Ok(())
    }

    fn ensure_kv_pages_for(
        radix: &RadixCache,
        tokens_per_page: usize,
        seq: &mut SequenceState,
        target_tokens: usize,
    ) -> Result<()> {
        let required_pages = target_tokens.div_ceil(tokens_per_page);
        let current_pages = seq.block_table.len();
        if required_pages > current_pages {
            let new_pages = radix.alloc_pages_or_evict(required_pages - current_pages)?;
            seq.block_table.extend_from_slice(&new_pages);
        }
        Ok(())
    }

    fn pack_sequence_slice(
        tpp: usize,
        plan: &mut BatchPlan,
        seq: &mut SequenceState,
        num_tokens: usize,
        kind: ScheduledKind,
        emits_sample: bool,
    ) {
        let start_pos = seq.kv_computed_len;
        let end_pos = start_pos + num_tokens;
        let token_offset = plan.input_tokens.len() as u32;
        plan.input_tokens
            .extend_from_slice(&seq.tokens[start_pos..end_pos]);

        for pos in start_pos..end_pos {
            plan.positions.push(pos as u32);
            let page_idx = pos / tpp;
            let page_off = pos % tpp;
            let phys_slot = seq.block_table[page_idx].0 * (tpp as u32) + (page_off as u32);
            plan.out_cache_loc.push(phys_slot);
        }

        let page_table_offset = plan.flat_page_table.len() as u32;
        let visible_pages = end_pos.div_ceil(tpp);
        plan.flat_page_table
            .extend_from_slice(&seq.block_table[..visible_pages]);
        plan.qo_indptr.push(plan.input_tokens.len() as u32);
        plan.kv_page_indptr.push(plan.flat_page_table.len() as u32);

        let bitmask_row = if emits_sample {
            seq.grammar.as_ref().map(|g| {
                let row = (plan.vocab_bitmask_words.len() / plan.bitmask_stride_words) as u32;
                plan.vocab_bitmask_words
                    .extend_from_slice(g.current_mask().as_words());
                row
            })
        } else {
            None
        };

        seq.kv_computed_len = end_pos;
        seq.pending_jump_kv = 0;

        plan.sequences.push(SequenceSliceMeta {
            seq_id: seq.seq_id,
            kind,
            token_offset,
            num_tokens: num_tokens as u32,
            seq_kv_len: end_pos as u32,
            page_table_offset,
            page_table_len: visible_pages as u32,
            bitmask_row,
            emits_sample,
            temperature: seq.sampling.temperature,
        });
    }

    pub fn commit_batch_output(&mut self, output: &BatchOutput) -> Result<()> {
        let mut retired: SmallVec<[SeqId; 8]> = SmallVec::new();
        for sample in &output.sampled {
            let Some(seq) = self.sequences.get_mut(&sample.seq_id) else {
                continue;
            };
            let mut emitted: SmallVec<[u32; 8]> = SmallVec::new();
            let mut finish: Option<FinishReason> = None;

            for tok in sample.iter_tokens() {
                if let Some(ref mut cursor) = seq.grammar {
                    if !cursor.advance(tok) {
                        finish = Some(FinishReason::Aborted);
                        break;
                    }
                    seq.tokens.push(tok);
                    emitted.push(tok);
                    let jumped = cursor.take_jump_forward();
                    if !jumped.is_empty() {
                        seq.pending_jump_kv += jumped.len();
                        seq.tokens.extend_from_slice(&jumped);
                        emitted.extend_from_slice(&jumped);
                    }
                    if cursor.is_terminal() {
                        finish = Some(FinishReason::GrammarTerminal);
                        break;
                    }
                } else {
                    seq.tokens.push(tok);
                    emitted.push(tok);
                }

                if seq.sampling.stop_token_ids.contains(&tok) {
                    finish = Some(FinishReason::StopToken);
                    break;
                } else if seq.generated_len() >= seq.sampling.max_new_tokens {
                    finish = Some(FinishReason::MaxTokens);
                    break;
                }
            }

            // When speculative decoding emits `k > 1` tokens in one target pass, the first
            // `k - 1` tokens (`extra_tokens.len()`) were already verified and committed into
            // target KV/SSM state; advance `kv_computed_len` and ensure backing pages exist
            // so the next decode step starts at the final bonus/resampled token only.
            if finish.is_none() && !sample.extra_tokens.is_empty() {
                let target_kv = (seq.kv_computed_len + sample.extra_tokens.len())
                    .min(seq.tokens.len().saturating_sub(1));
                if target_kv > seq.kv_computed_len {
                    Self::ensure_kv_pages_for(&self.radix, self.tokens_per_page, seq, target_kv)?;
                    seq.kv_computed_len = target_kv;
                }
            }

            let send_res = seq.response_tx.send(TokenDelta {
                seq_id: seq.seq_id,
                new_tokens: emitted,
                finish_reason: finish,
            });
            if send_res.is_err() && finish.is_none() {
                finish = Some(FinishReason::Aborted);
            }

            if let Some(reason) = finish {
                seq.stage = SequenceStage::Finished(reason);
                retired.push(seq.seq_id);
            } else if seq.stage == SequenceStage::Prefill {
                seq.stage = SequenceStage::Decode;
                self.active_decode.push(seq.seq_id);
            }
        }
        for seq_id in retired {
            self.retire_sequence(seq_id)?;
        }
        Ok(())
    }

    fn retire_sequence(&mut self, seq_id: SeqId) -> Result<()> {
        self.active_decode.retain(|&id| id != seq_id);
        self.active_prefill.retain(|&id| id != seq_id);
        if let Some(mut seq) = self.sequences.remove(&seq_id) {
            let valid_kv_tokens = seq.kv_computed_len.min(seq.tokens.len());
            let full_pages = valid_kv_tokens / self.tokens_per_page;
            if let Some(lease) = seq.prefix_lease.take() {
                let _ = lease.finish_and_insert(
                    &seq.tokens[..full_pages * self.tokens_per_page],
                    &seq.block_table[..full_pages],
                )?;
            }
            for page in seq.block_table {
                self.radix.slab().release_page(page)?;
            }
            self.engine_state.mark_request_end();
        }
        Ok(())
    }
}
