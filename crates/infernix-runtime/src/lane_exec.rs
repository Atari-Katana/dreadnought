//! Per-lane GPU execution state: initialization with prefix cache restore, chunked prefill,
//! plain decode, N-gram speculative verify + GDN/KV rollback, grammar masking, and token commit.

use std::collections::HashMap;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};

use infernix_core::cuda::{CudaContext, CudaStream};
use infernix_models::gdn_layer::GdnDeviceBackup;
use infernix_text::grammar::GrammarSession;
use infernix_text::tokenizer::Tokenizer;

pub use crate::engine::{
    CompletionTx, LogitsJob, LogitsTx, QueuedGeneration, ScoreJob, ScoreTx, TokenCallback,
    WorkerQueue, WorkerShared,
};

use crate::error::{RuntimeError, RuntimeResult};
use crate::model_program::{HostStateSnapshot, LaneState, LoadedModel};
use crate::model_snapshot::{count_commit_until_stop, stop_triggered};
use crate::prefix_index::{PrefixCacheIndex, SnapshotRef};
use crate::sampling::{can_gpu_sample, sample_next_token};
use crate::scheduler::{RequestSlotState, ScheduledRequest};
use crate::speculative::{
    DraftCalibration, NgramProposer, calibrated_neural_steps, verify_draft_chain,
};
use crate::types::{GenerationRequest, GenerationTokenEvent, RuntimeStats};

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
    pub pending_gpu_tok: Option<(i32, f32)>,
    pub generated: Vec<i32>,
    pub full_hist: Vec<i32>,
    pub logprobs: Vec<f32>,
    pub spec_proposed: u32,
    pub spec_accepted: u32,
    pub pinned_snap: Option<SnapshotRef>,
    pub gdn_backup: Option<GdnDeviceBackup>,
    pub mask_scratch: Vec<u32>,
    pub beacon: crate::lane_beacon::LaneBeaconState,
}

#[allow(clippy::too_many_arguments)]
pub fn init_active_lane(
    id: u64,
    admission_bypasses: u32,
    mut req: GenerationRequest,
    cancelled: Arc<AtomicBool>,
    on_token: Option<TokenCallback>,
    done_tx: CompletionTx,
    ctx: &CudaContext,
    stream: &CudaStream,
    model: &LoadedModel,
    max_seq: usize,
    lane_pool: &mut Vec<LaneState>,
    prefix_index: &mut PrefixCacheIndex,
    snapshots: &HashMap<SnapshotRef, HostStateSnapshot>,
    stats: &Mutex<RuntimeStats>,
) -> Result<ActiveLane, (CompletionTx, RuntimeError)> {
    let rt = &infernix_core::tuning::active_tuning().runtime;
    let beacon = match crate::lane_beacon::resolve_lane_beacon(&mut req, model, max_seq, rt.lane_admission_slack_tokens) {
        Ok(b) => b,
        Err(e) => return Err((done_tx, e)),
    };
    let mut lane_state = match lane_pool.pop() {
        Some(mut reused) => {
            if let Err(e) = reused.reset_for_reuse(stream) {
                return Err((done_tx, e));
            }
            reused
        }
        None => match model.new_state(ctx, max_seq) {
            Ok(s) => s,
            Err(e) => return Err((done_tx, e)),
        },
    };
    let mut cached_prefix = 0usize;
    let mut pinned_snap = None;
    if req.allow_prefix_reuse
        && req.prompt_tokens.len() >= rt.prefix_min_tokens.max(2)
        && let Ok(matched) = prefix_index.match_prefix(&req.prompt_tokens, &[])
    {
        let choice = prefix_index.choose_admission(&matched, req.prompt_tokens.len() as u32);
        if let Some(cidx) = choice.candidate_idx {
            let sref = matched.candidates[cidx].snapshot;
            if let Some(snap) = snapshots.get(&sref)
                && snap.past_len > 0
                && snap.past_len < req.prompt_tokens.len()
                && snap
                    .drafter
                    .as_ref()
                    .is_none_or(|d| d.ctx_len <= snap.past_len)
                && model.has_gdn_state() != snap.gdn_layers.is_empty()
                && (model.drafter.is_some() == snap.drafter.is_some())
                && lane_state.restore_snapshot(ctx, stream, snap).is_ok()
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
    let full_hist = req.prompt_tokens.clone();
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
        pending_gpu_tok: None,
        generated: Vec::new(),
        full_hist,
        logprobs: Vec::new(),
        spec_proposed: 0,
        spec_accepted: 0,
        pinned_snap,
        gdn_backup: None,
        mask_scratch: Vec::new(),
        beacon,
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
    let ablate = active.req.apply_ablate.unwrap_or(apply_ablate_default);
    if let Some(consumed) = crate::lane_beacon::maybe_compress_prefill_chunk(
        &mut active.beacon, ctx, stream, model, &mut active.lane_state, &active.req.prompt_tokens, active.prefill_cursor, ablate,
    )? {
        active.prefill_cursor += consumed;
        active.sched.prefill_remaining_tokens = (active.req.prompt_tokens.len() - active.prefill_cursor) as u32;
        crate::lane_beacon::maybe_evict_kv(&mut active.beacon, ctx, stream, model, &mut active.lane_state, false)?;
        return Ok(consumed as u32);
    }
    let eff_max = crate::lane_beacon::effective_prefill_chunk_max(
        active.beacon, chunk_max, active.lane_state.past_len(), active.req.prompt_tokens.len() - active.prefill_cursor,
    );
    let end = (active.prefill_cursor + eff_max).min(active.req.prompt_tokens.len());
    let chunk = &active.req.prompt_tokens[active.prefill_cursor..end];
    let is_final = end == active.req.prompt_tokens.len();
    if !is_final {
        model.forward_prefill_discard(ctx, stream, &mut active.lane_state, chunk, ablate)?;
    } else if active.req.max_tokens > 0
        && active.grammar.is_none()
        && can_gpu_sample(&active.req)
        && model.supports_gpu_sample()
    {
        let seed = active.req.sampling.seed;
        let tok_lp = model.forward_sample_next(
            ctx,
            stream,
            &mut active.lane_state,
            chunk,
            ablate,
            &active.req.sampling,
            seed,
        )?;
        active.pending_gpu_tok = Some(tok_lp);
    } else {
        let logits = model.forward_prefill(ctx, stream, &mut active.lane_state, chunk, ablate)?;
        let vocab = model.vocab_size();
        active.pending_logits = Some(logits[logits.len() - vocab..].to_vec());
    }
    active.prefill_cursor = end;
    active.sched.prefill_remaining_tokens = (active.req.prompt_tokens.len() - end) as u32;
    crate::lane_beacon::maybe_evict_kv(&mut active.beacon, ctx, stream, model, &mut active.lane_state, is_final)?;
    if is_final {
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

    if let Some((tok, lp)) = active.pending_gpu_tok.take() {
        if commit_token(active, tok, lp) {
            active.sched.state = RequestSlotState::Finished;
        }
        return Ok(());
    }

    if active.pending_logits.is_none() {
        crate::lane_beacon::maybe_evict_kv(&mut active.beacon, ctx, stream, model, &mut active.lane_state, true)?;
        let last_tok = *active.full_hist.last().unwrap();
        let (draft, draft_probs) = if rem_gen > 1 && active.grammar.is_none() && !active.beacon.active() {
            if model.drafter.is_some() {
                let steps =
                    calibrated_neural_steps(calibration, model.drafter_default_steps(), rem_gen);
                if steps > 0
                    && let Some(out) = model.propose_neural_draft(
                        ctx,
                        stream,
                        &mut active.lane_state,
                        last_tok,
                        steps,
                    )?
                {
                    (out.tokens, Some(out.probs))
                } else {
                    (Vec::new(), None)
                }
            } else if ngram.max_draft > 0 {
                (ngram.propose(&active.full_hist, rem_gen - 1), None)
            } else {
                (Vec::new(), None)
            }
        } else {
            (Vec::new(), None)
        };
        if !draft.is_empty() && active.grammar.is_none() {
            let has_gdn = model.has_gdn_state();
            let host_snap = if has_gdn && model.drafter.is_some() {
                Some(active.lane_state.capture_snapshot(stream)?)
            } else {
                if has_gdn {
                    active
                        .lane_state
                        .capture_gdn_backup(ctx, stream, &mut active.gdn_backup)?;
                }
                None
            };
            let pre_len = active.lane_state.past_len();
            let mut verify_in = Vec::with_capacity(1 + draft.len());
            verify_in.push(last_tok);
            verify_in.extend_from_slice(&draft);
            let (target_logits, tap_out) = if model.drafter.is_some() {
                let tap = model.forward_tapped(
                    ctx,
                    stream,
                    &mut active.lane_state,
                    &verify_in,
                    ablate,
                )?;
                (tap.logits.clone(), Some(tap))
            } else {
                (
                    model.forward(ctx, stream, &mut active.lane_state, &verify_in, ablate)?,
                    None,
                )
            };
            let seed = active.req.sampling.seed ^ (active.generated.len() as u64);
            let dec = verify_draft_chain(
                &target_logits,
                vocab,
                &draft,
                draft_probs.as_deref(),
                &active.req.sampling,
                &active.full_hist,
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
            let obs_p = draft_probs.as_deref().unwrap_or(&ones);
            let w = infernix_core::tuning::active_tuning()
                .runtime
                .spec_cal_ewma_weight;
            calibration.observe(obs_p, draft.len(), dec.drafts_accepted, w);

            let commit = planned_emit_count(active, &dec.accepted_tokens);
            if commit < verify_in.len() {
                if let Some(gs) = &host_snap {
                    active.lane_state.restore_snapshot(ctx, stream, gs)?;
                    let _ = model.forward_and_ingest(
                        ctx,
                        stream,
                        &mut active.lane_state,
                        &verify_in[..commit],
                        ablate,
                    )?;
                } else if let Some(backup) = &active.gdn_backup {
                    active.lane_state.restore_gdn_backup(stream, backup)?;
                    active.lane_state.truncate_len(pre_len);
                    model.forward_prefill_discard(
                        ctx,
                        stream,
                        &mut active.lane_state,
                        &verify_in[..commit],
                        ablate,
                    )?;
                } else {
                    active.lane_state.truncate_len(pre_len + commit);
                    if let Some(tp) = &tap_out {
                        model.ingest_drafter_prefix(
                            ctx,
                            stream,
                            &mut active.lane_state,
                            &verify_in,
                            tp,
                            commit,
                        )?;
                    }
                }
            } else if let Some(tp) = &tap_out {
                model.ingest_drafter_prefix(
                    ctx,
                    stream,
                    &mut active.lane_state,
                    &verify_in,
                    tp,
                    commit,
                )?;
            }
            for &(tok, lp) in &dec.accepted_tokens[..commit] {
                if commit_token(active, tok, lp) {
                    active.sched.state = RequestSlotState::Finished;
                    return Ok(());
                }
            }
            return Ok(());
        }

        if active.grammar.is_none() && can_gpu_sample(&active.req) && model.supports_gpu_sample() {
            let seed = active.req.sampling.seed ^ (active.generated.len() as u64);
            let (tok, lp) = model.forward_sample_next(
                ctx,
                stream,
                &mut active.lane_state,
                &[last_tok],
                ablate,
                &active.req.sampling,
                seed,
            )?;
            if commit_token(active, tok, lp) {
                active.sched.state = RequestSlotState::Finished;
            }
            return Ok(());
        }
        let logits =
            model.forward_and_ingest(ctx, stream, &mut active.lane_state, &[last_tok], ablate)?;
        active.pending_logits = Some(logits);
    }

    let logits = active.pending_logits.take().unwrap();
    let eos_slice = &active.req.stop.eos_tokens;
    let has_mask = if let Some((sess, tok)) = active.grammar.as_ref() {
        active.mask_scratch.resize(vocab.div_ceil(32), 0);
        sess.fill_token_bitmask(tok, eos_slice, &mut active.mask_scratch);
        true
    } else {
        false
    };
    let seed = active.req.sampling.seed ^ (active.generated.len() as u64);
    let (tok, lp) = sample_next_token(
        &logits,
        &active.req.sampling,
        &active.full_hist,
        has_mask.then_some(active.mask_scratch.as_slice()),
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

fn planned_emit_count(active: &ActiveLane, accepted: &[(i32, f32)]) -> usize {
    count_commit_until_stop(
        &active.req,
        active.grammar.as_ref().map(|(s, _)| s),
        &active.generated,
        accepted,
    )
}

fn commit_token(active: &mut ActiveLane, tok: i32, lp: f32) -> bool {
    let step_idx = active.generated.len() as u32;
    active.generated.push(tok);
    active.full_hist.push(tok);
    active.logprobs.push(lp);
    if let Some(cb) = active.on_token.as_mut() {
        cb(GenerationTokenEvent {
            token_id: tok,
            logprob: lp,
            step_index: step_idx,
        });
    }
    stop_triggered(
        &active.req,
        active.grammar.as_ref().map(|(s, _)| s),
        &active.generated,
        tok,
    )
}
