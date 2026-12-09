//! Per-lane GPU execution state: initialization with prefix cache restore, chunked prefill,
//! plain decode, N-gram speculative verify + GDN/KV rollback, grammar masking, and token commit.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Condvar, Mutex};

use infernix_core::cuda::{CudaContext, CudaStream};
use infernix_text::grammar::GrammarSession;
use infernix_text::tokenizer::Tokenizer;

use crate::error::{RuntimeError, RuntimeResult};
use crate::model_program::{HostStateSnapshot, LaneState, LoadedModel};
use crate::prefix_index::{PrefixCacheIndex, SnapshotRef};
use crate::sampling::sample_next_token;
use crate::scheduler::{RequestSlotState, ScheduledRequest};
use crate::speculative::{DraftCalibration, NgramProposer, verify_draft_chain};
use crate::types::{
    GenerationRequest, GenerationResult, GenerationTokenEvent, RuntimeStats, ScoreResult,
    SlotSnapshot,
};

pub type TokenCallback = Box<dyn FnMut(GenerationTokenEvent) + Send>;
pub type CompletionTx = std::sync::mpsc::Sender<RuntimeResult<GenerationResult>>;
pub type ScoreTx = std::sync::mpsc::Sender<RuntimeResult<ScoreResult>>;
pub type LogitsTx = std::sync::mpsc::Sender<RuntimeResult<Vec<f32>>>;

pub struct QueuedGeneration {
    pub id: u64,
    pub admission_bypasses: u32,
    pub req: GenerationRequest,
    pub cancelled: Arc<AtomicBool>,
    pub on_token: Option<TokenCallback>,
    pub done_tx: CompletionTx,
}

pub struct ScoreJob {
    pub tokens: Vec<i32>,
    pub first_target: usize,
    pub apply_ablate: bool,
    pub done_tx: ScoreTx,
}

pub struct LogitsJob {
    pub tokens: Vec<i32>,
    pub apply_ablate: bool,
    pub done_tx: LogitsTx,
}

pub struct WorkerQueue {
    pub stopping: bool,
    pub fresh: VecDeque<QueuedGeneration>,
    pub score_jobs: VecDeque<ScoreJob>,
    pub logits_jobs: VecDeque<LogitsJob>,
}

pub struct WorkerShared {
    pub queue: Mutex<WorkerQueue>,
    pub cv: Condvar,
    pub stats: Mutex<RuntimeStats>,
    pub slots_snapshot: Mutex<Vec<SlotSnapshot>>,
}

pub struct ActiveLane {
    pub sched: ScheduledRequest,
    pub req: GenerationRequest,
    pub cancelled: Arc<AtomicBool>,
    pub on_token: Option<TokenCallback>,
    pub done_tx: CompletionTx,
    pub lane_state: LaneState,
    pub grammar: Option<(GrammarSession, Arc<Tokenizer>)>,
    pub prefill_cursor: usize,
    pub cached_prefix_tokens: u32,
    pub pending_logits: Option<Vec<f32>>,
    pub generated: Vec<i32>,
    pub logprobs: Vec<f32>,
    pub spec_proposed: u32,
    pub spec_accepted: u32,
    pub pinned_snap: Option<SnapshotRef>,
}

#[allow(clippy::too_many_arguments)]
pub fn init_active_lane(
    id: u64,
    admission_bypasses: u32,
    req: GenerationRequest,
    cancelled: Arc<AtomicBool>,
    on_token: Option<TokenCallback>,
    done_tx: CompletionTx,
    ctx: &CudaContext,
    stream: &CudaStream,
    model: &LoadedModel,
    max_seq: usize,
    prefix_index: &mut PrefixCacheIndex,
    snapshots: &HashMap<SnapshotRef, HostStateSnapshot>,
    stats: &Mutex<RuntimeStats>,
) -> Result<ActiveLane, (CompletionTx, RuntimeError)> {
    let needed_seq = req.prompt_tokens.len() + req.max_tokens as usize + 8;
    if needed_seq > max_seq {
        return Err((
            done_tx,
            RuntimeError::CapacityRefused(format!(
                "prompt+max_tokens ({needed_seq}) exceeds configured KV capacity ({max_seq})"
            )),
        ));
    }
    let mut lane_state = match model.new_state(ctx, max_seq) {
        Ok(s) => s,
        Err(e) => return Err((done_tx, e)),
    };
    let mut cached_prefix = 0usize;
    let mut pinned_snap = None;
    if req.allow_prefix_reuse
        && req.prompt_tokens.len() >= 2
        && let Ok(matched) = prefix_index.match_prefix(&req.prompt_tokens, &[])
    {
        let choice = prefix_index.choose_admission(&matched, req.prompt_tokens.len() as u32);
        if let Some(cidx) = choice.candidate_idx {
            let sref = matched.candidates[cidx].snapshot;
            if let Some(snap) = snapshots.get(&sref)
                && model.has_gdn_state() != snap.gdn_layers.is_empty()
                && lane_state.restore_snapshot(stream, snap).is_ok()
            {
                cached_prefix = snap.past_len;
                prefix_index.pin_path(sref);
                pinned_snap = Some(sref);
                let mut st = stats.lock().unwrap();
                st.prefix_cache_hits += 1;
                st.cached_prompt_tokens_reused += cached_prefix as u64;
            }
        }
    }
    if cached_prefix == 0 {
        stats.lock().unwrap().prefix_cache_misses += 1;
    }
    let grammar = req
        .compiled_grammar
        .as_ref()
        .zip(req.tokenizer.as_ref())
        .map(|(g, t)| (g.start_session(None), Arc::clone(t)));

    let rem = (req.prompt_tokens.len() - cached_prefix) as u32;
    let sched = ScheduledRequest {
        id,
        is_decision: req.decision,
        admission_bypasses,
        state: if rem > 0 {
            RequestSlotState::Prefilling
        } else {
            RequestSlotState::DecodeReady
        },
        prefill_remaining_tokens: rem,
        pause_replay_tokens: cached_prefix as u32,
        materializing: false,
        recovery_pending: false,
        licensed_remaining: req.max_tokens,
    };
    Ok(ActiveLane {
        sched,
        req,
        cancelled,
        on_token,
        done_tx,
        lane_state,
        grammar,
        prefill_cursor: cached_prefix,
        cached_prefix_tokens: cached_prefix as u32,
        pending_logits: None,
        generated: Vec::new(),
        logprobs: Vec::new(),
        spec_proposed: 0,
        spec_accepted: 0,
        pinned_snap,
    })
}

#[allow(clippy::too_many_arguments)]
pub fn run_prefill_chunk(
    active: &mut ActiveLane,
    ctx: &CudaContext,
    stream: &CudaStream,
    model: &LoadedModel,
    chunk_max: usize,
    apply_ablate_default: bool,
) -> RuntimeResult<u32> {
    let end = (active.prefill_cursor + chunk_max.max(1)).min(active.req.prompt_tokens.len());
    let chunk = &active.req.prompt_tokens[active.prefill_cursor..end];
    let ablate = active.req.apply_ablate.unwrap_or(apply_ablate_default);
    let logits = model.forward(ctx, stream, &mut active.lane_state, chunk, ablate)?;
    let vocab = model.vocab_size();
    active.prefill_cursor = end;
    active.sched.prefill_remaining_tokens = (active.req.prompt_tokens.len() - end) as u32;
    if end == active.req.prompt_tokens.len() {
        active.pending_logits = Some(logits[logits.len() - vocab..].to_vec());
        active.sched.state = if active.req.max_tokens == 0 {
            RequestSlotState::Finished
        } else {
            RequestSlotState::DecodeReady
        };
    }
    Ok(chunk.len() as u32)
}

#[allow(clippy::too_many_arguments)]
pub fn decode_one_lane(
    active: &mut ActiveLane,
    ctx: &CudaContext,
    stream: &CudaStream,
    model: &LoadedModel,
    ngram: &NgramProposer,
    calibration: &mut DraftCalibration,
    stats: &Mutex<RuntimeStats>,
    apply_ablate_default: bool,
) -> RuntimeResult<()> {
    let vocab = model.vocab_size();
    let ablate = active.req.apply_ablate.unwrap_or(apply_ablate_default);
    let max_gen = active.req.max_tokens as usize;
    let rem_gen = max_gen.saturating_sub(active.generated.len());
    if rem_gen == 0 {
        active.sched.state = RequestSlotState::Finished;
        return Ok(());
    }

    let mut full_hist = active.req.prompt_tokens.clone();
    full_hist.extend_from_slice(&active.generated);

    if active.pending_logits.is_none() {
        let last_tok = *full_hist.last().unwrap();
        let draft = if rem_gen > 1 && ngram.max_draft > 0 {
            ngram.propose(&full_hist, rem_gen - 1)
        } else {
            Vec::new()
        };
        if !draft.is_empty() && active.grammar.is_none() {
            let gdn_snap = if model.has_gdn_state() {
                Some(active.lane_state.capture_snapshot(stream)?)
            } else {
                None
            };
            let pre_len = active.lane_state.past_len();
            let mut verify_in = Vec::with_capacity(1 + draft.len());
            verify_in.push(last_tok);
            verify_in.extend_from_slice(&draft);
            let target_logits =
                model.forward(ctx, stream, &mut active.lane_state, &verify_in, ablate)?;
            let seed = active.req.sampling.seed ^ (active.generated.len() as u64);
            let dec = verify_draft_chain(
                &target_logits,
                vocab,
                &draft,
                None,
                &active.req.sampling,
                &full_hist,
                seed,
                None,
                Some(active.req.reasoning_ban),
            )?;
            active.spec_proposed += draft.len() as u32;
            active.spec_accepted += dec.drafts_accepted as u32;
            {
                let mut st = stats.lock().unwrap();
                st.spec_proposed_tokens += draft.len() as u64;
                st.spec_accepted_tokens += dec.drafts_accepted as u64;
            }
            let ones = vec![1.0f32; draft.len()];
            calibration.observe(&ones, draft.len(), dec.drafts_accepted, 0.2);

            if dec.drafts_accepted < draft.len() {
                if let Some(gs) = &gdn_snap {
                    active.lane_state.restore_snapshot(stream, gs)?;
                    let replay = &verify_in[..1 + dec.drafts_accepted];
                    let _ = model.forward(ctx, stream, &mut active.lane_state, replay, ablate)?;
                } else {
                    active
                        .lane_state
                        .truncate_len(pre_len + 1 + dec.drafts_accepted);
                }
            }
            for (tok, lp) in dec.accepted_tokens {
                if commit_token(active, tok, lp) {
                    active.sched.state = RequestSlotState::Finished;
                    return Ok(());
                }
            }
            return Ok(());
        }

        let logits = model.forward(ctx, stream, &mut active.lane_state, &[last_tok], ablate)?;
        active.pending_logits = Some(logits);
    }

    let logits = active.pending_logits.take().unwrap();
    let eos_slice = &active.req.stop.eos_tokens;
    let mask_words = active.grammar.as_ref().map(|(sess, tok)| {
        let mut words = vec![0u32; vocab.div_ceil(32)];
        sess.fill_token_bitmask(tok, eos_slice, &mut words);
        words
    });
    let seed = active.req.sampling.seed ^ (active.generated.len() as u64);
    let (tok, lp) = sample_next_token(
        &logits,
        &active.req.sampling,
        &full_hist,
        mask_words.as_deref(),
        Some(active.req.reasoning_ban),
        seed,
    )?;
    if let Some((sess, tzer)) = &mut active.grammar {
        sess.accept_token(tzer, eos_slice, tok);
    }
    if commit_token(active, tok, lp) {
        active.sched.state = RequestSlotState::Finished;
    }
    Ok(())
}

fn commit_token(active: &mut ActiveLane, tok: i32, lp: f32) -> bool {
    let step_idx = active.generated.len() as u32;
    let is_eos = !active.req.stop.ignore_eos && active.req.stop.eos_tokens.contains(&tok);
    active.generated.push(tok);
    active.logprobs.push(lp);
    if let Some(cb) = active.on_token.as_mut() {
        cb(GenerationTokenEvent {
            token_id: tok,
            logprob: lp,
            step_index: step_idx,
        });
    }
    let stopped_seq = active
        .req
        .stop
        .stop_sequences
        .iter()
        .any(|seq| !seq.is_empty() && active.generated.ends_with(seq));
    let reached_len = active.generated.len() >= active.req.max_tokens as usize;
    let grammar_done = active
        .grammar
        .as_ref()
        .is_some_and(|(s, _)| s.is_complete() && is_eos);
    is_eos || stopped_seq || reached_len || grammar_done
}
