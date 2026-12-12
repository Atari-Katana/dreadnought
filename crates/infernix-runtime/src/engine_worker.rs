//! Dedicated CUDA worker thread loop: admission, scoring jobs, cancellation,
//! multi-lane prefill/decode coordination, and prefix-cache snapshot publishing.

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::thread;
use std::time::Instant;

use infernix_core::cuda::{CudaContext, CudaStream};
use infernix_core::kv_format::PAGED_KV_PAGE_SIZE;
use infernix_models::load_options::LoadOptions;

use crate::error::{RuntimeError, RuntimeResult};
use crate::lane_exec::{ActiveLane, decode_one_lane, init_active_lane, run_prefill_chunk};
pub use crate::lane_exec::{
    LogitsJob, LogitsTx, QueuedGeneration, ScoreJob, ScoreTx, WorkerQueue, WorkerShared,
};
use crate::model_program::{HostStateSnapshot, LaneState, LoadedModel};
use crate::prefix_index::{PrefixCacheIndex, SnapshotKind, SnapshotRef};
use crate::scheduler::{RequestSlotState, ScheduledRequest, Scheduler};
use crate::speculative::{DraftCalibration, NgramProposer};
use crate::types::{
    EngineOptions, FinishReason, GenerationResult, MAX_CONCURRENCY, ModelMetadata, SlotSnapshot,
};

pub struct EngineWorkerState {
    model: LoadedModel,
    opts: EngineOptions,
    max_seq: usize,
    shared: Arc<WorkerShared>,
    scheduler: Scheduler,
    prefix_index: PrefixCacheIndex,
    snapshots: HashMap<SnapshotRef, HostStateSnapshot>,
    ngram: NgramProposer,
    calibration: DraftCalibration,
    slots: Vec<Option<ActiveLane>>,
    lane_pool: Vec<LaneState>,
    // Drop device objects above before `stream` and `ctx` (Rust drops fields in declaration order).
    stream: CudaStream,
    ctx: CudaContext,
}

impl EngineWorkerState {
    pub fn spawn(
        opts: EngineOptions,
        load_opts: LoadOptions,
        max_seq: usize,
        shared: Arc<WorkerShared>,
    ) -> RuntimeResult<(thread::JoinHandle<()>, ModelMetadata)> {
        let (init_tx, init_rx) = std::sync::mpsc::channel();
        let handle = thread::Builder::new()
            .name("infernix-engine-worker".into())
            .spawn(move || {
                let startup = (|| -> RuntimeResult<(Self, ModelMetadata)> {
                    let ctx = CudaContext::new(opts.device_ordinal)?;
                    ctx.make_current()?;
                    let stream = CudaStream::new(&ctx)?;
                    let (model, meta) = LoadedModel::load_with_kv(
                        &ctx,
                        &opts.artifact_path,
                        &load_opts,
                        opts.kv_format,
                    )?;
                    let conc = opts.concurrency.clamp(1, MAX_CONCURRENCY) as usize;
                    let mut slots = Vec::with_capacity(conc);
                    for _ in 0..conc {
                        slots.push(None);
                    }
                    let prefix_index = PrefixCacheIndex::new(Default::default())?;
                    let ngram = NgramProposer::new(
                        opts.speculative.ngram_min_match.max(2),
                        opts.speculative.ngram_draft_tokens,
                    );
                    Ok((
                        Self {
                            ctx,
                            stream,
                            model,
                            opts,
                            max_seq,
                            shared: Arc::clone(&shared),
                            scheduler: Scheduler::default(),
                            prefix_index,
                            snapshots: HashMap::new(),
                            ngram,
                            calibration: DraftCalibration::default(),
                            slots,
                            lane_pool: Vec::new(),
                        },
                        meta,
                    ))
                })();

                match startup {
                    Ok((mut worker, meta)) => {
                        let _ = init_tx.send(Ok(meta));
                        worker.run_loop();
                    }
                    Err(e) => {
                        let _ = init_tx.send(Err(e));
                    }
                }
            })?;

        let meta = init_rx.recv().map_err(|_| RuntimeError::ShuttingDown)??;
        Ok((handle, meta))
    }

    fn run_loop(&mut self) {
        if let Err(e) = self.ctx.make_current() {
            self.fail_all_with(&e.into());
            return;
        }
        loop {
            let (score_job, logits_job) = {
                let mut q = self.shared.queue.lock().unwrap();
                while !q.stopping
                    && q.fresh.is_empty()
                    && q.score_jobs.is_empty()
                    && q.logits_jobs.is_empty()
                    && self.slots.iter().all(Option::is_none)
                {
                    q = self.shared.cv.wait(q).unwrap();
                }
                if q.stopping
                    && self.slots.iter().all(Option::is_none)
                    && q.fresh.is_empty()
                    && q.score_jobs.is_empty()
                    && q.logits_jobs.is_empty()
                {
                    break;
                }
                (q.score_jobs.pop_front(), q.logits_jobs.pop_front())
            };
            if let Some(job) = score_job {
                let res = self.model.causal_score(
                    &self.ctx,
                    &self.stream,
                    &job.tokens,
                    job.first_target,
                    job.apply_ablate,
                    self.max_seq,
                );
                let _ = job.done_tx.send(res);
                continue;
            }
            if let Some(ljob) = logits_job {
                let res = self.model.last_token_logits(
                    &self.ctx,
                    &self.stream,
                    &ljob.tokens,
                    ljob.apply_ablate,
                    self.max_seq,
                );
                let _ = ljob.done_tx.send(res);
                continue;
            }
            self.admit_waiting();
            self.cancel_aborted();
            self.step_one_prefill();
            self.step_decode_round();
            self.retire_finished();
            self.publish_slots_snapshot();
        }
        let _ = self.stream.synchronize();
        self.slots.clear();
        self.lane_pool.clear();
    }

    fn publish_slots_snapshot(&self) {
        let snap: Vec<SlotSnapshot> = self
            .slots
            .iter()
            .enumerate()
            .map(|(i, slot)| match slot {
                Some(a) => SlotSnapshot {
                    lane: i as u32,
                    busy: true,
                    request_id: Some(a.sched.id),
                    decision: a.sched.is_decision,
                    prefill_remaining: a.sched.prefill_remaining_tokens,
                    generated_tokens: a.generated.len() as u32,
                },
                None => SlotSnapshot {
                    lane: i as u32,
                    busy: false,
                    ..SlotSnapshot::default()
                },
            })
            .collect();
        *self.shared.slots_snapshot.lock().unwrap() = snap;
    }

    fn admit_waiting(&mut self) {
        let conc = self.slots.len() as u32;
        loop {
            let next_req = {
                let mut q = self.shared.queue.lock().unwrap();
                if q.fresh.is_empty() || self.slots.iter().all(Option::is_some) {
                    break;
                }
                let mut sched_view: VecDeque<ScheduledRequest> = q
                    .fresh
                    .iter()
                    .map(|g| ScheduledRequest {
                        id: g.id,
                        is_decision: g.req.decision,
                        admission_bypasses: g.admission_bypasses,
                        state: RequestSlotState::Prefilling,
                        prefill_remaining_tokens: g.req.prompt_tokens.len() as u32,
                        pause_replay_tokens: 0,
                        materializing: false,
                        recovery_pending: false,
                        licensed_remaining: g.req.max_tokens,
                    })
                    .collect();
                self.scheduler.begin_admission_scan();
                let cand_ids = self.scheduler.fresh_candidates(&sched_view, conc);
                let mut picked = None;
                for cid in cand_ids {
                    let decision = sched_view
                        .iter()
                        .find(|r| r.id == cid)
                        .is_some_and(|r| r.is_decision);
                    if let Some(lane) =
                        Scheduler::free_lane(conc, self.opts.decision_lanes, decision, |l| {
                            self.slots[l as usize].is_none()
                        })
                    {
                        picked = Some((cid, lane));
                        break;
                    }
                    self.scheduler.admission_candidate_checked(cid);
                }
                let Some((chosen_id, lane)) = picked else {
                    break;
                };
                let _ = self
                    .scheduler
                    .admitted(&mut sched_view, chosen_id, conc, true);
                let pos = q.fresh.iter().position(|g| g.id == chosen_id).unwrap();
                let chosen = q.fresh.remove(pos).unwrap();
                for waiting in &mut q.fresh {
                    if waiting.id < chosen.id {
                        waiting.admission_bypasses = waiting.admission_bypasses.saturating_add(1);
                    }
                }
                (lane as usize, chosen)
            };

            let (lane_idx, g) = next_req;
            match init_active_lane(
                g.id,
                g.admission_bypasses,
                g.req,
                g.cancelled,
                g.on_token,
                g.done_tx,
                &self.ctx,
                &self.stream,
                &self.model,
                self.max_seq,
                &mut self.lane_pool,
                &mut self.prefix_index,
                &self.snapshots,
                &self.shared.stats,
            ) {
                Ok(active) => {
                    self.slots[lane_idx] = Some(active);
                    self.shared.stats.lock().unwrap().admitted_requests += 1;
                }
                Err((done_tx, err)) => {
                    let _ = done_tx.send(Err(err));
                }
            }
        }
    }

    fn cancel_aborted(&mut self) {
        let mut to_drop = Vec::new();
        for (i, slot) in self.slots.iter_mut().enumerate() {
            if let Some(a) = slot
                && a.cancelled.load(Ordering::Acquire)
            {
                to_drop.push(i);
            }
        }
        for i in to_drop {
            if let Some(a) = self.slots[i].take() {
                if let Some(sr) = a.pinned_snap {
                    self.prefix_index.unpin_path(sr);
                }
                self.scheduler.finished(a.sched.id);
                self.shared.stats.lock().unwrap().cancelled_requests += 1;
                let completion_tokens = a.generated.len() as u32;
                self.lane_pool.push(a.lane_state);
                let _ = a.done_tx.send(Ok(GenerationResult {
                    tokens: a.generated,
                    logprobs: a.logprobs,
                    finish_reason: FinishReason::Cancelled,
                    prompt_tokens: a.req.prompt_tokens.len() as u32,
                    cached_prefix_tokens: a.cached_prefix_tokens,
                    completion_tokens,
                    spec_proposed_tokens: a.spec_proposed,
                    spec_accepted_tokens: a.spec_accepted,
                }));
            }
        }
    }

    fn step_one_prefill(&mut self) {
        let sched_view: Vec<Option<ScheduledRequest>> = self
            .slots
            .iter()
            .map(|s| s.as_ref().map(|a| a.sched.clone()))
            .collect();
        let conc = self.slots.len() as u32;
        let Some(lane_idx) = self.scheduler.next_prefill(&sched_view, conc) else {
            return;
        };
        let t0 = Instant::now();
        let (is_decision, req_id) = {
            let a = self.slots[lane_idx as usize].as_ref().unwrap();
            (a.sched.is_decision, a.sched.id)
        };
        let active = self.slots[lane_idx as usize].as_mut().unwrap();
        match run_prefill_chunk(
            active,
            &self.ctx,
            &self.stream,
            &self.model,
            self.opts.prefill_chunk_size,
            self.opts.apply_ablate_default,
        ) {
            Ok(tokens_run) => {
                self.scheduler
                    .served(req_id, t0.elapsed().as_nanos() as u64);
                let sched_after: Vec<Option<ScheduledRequest>> = self
                    .slots
                    .iter()
                    .map(|s| s.as_ref().map(|a| a.sched.clone()))
                    .collect();
                self.scheduler.prefill_executed(
                    lane_idx,
                    conc,
                    &sched_after,
                    tokens_run,
                    is_decision,
                );
            }
            Err(e) => {
                let taken = self.slots[lane_idx as usize].take().unwrap();
                if let Some(sr) = taken.pinned_snap {
                    self.prefix_index.unpin_path(sr);
                }
                self.scheduler.finished(taken.sched.id);
                let _ = taken.done_tx.send(Err(e));
            }
        }
    }

    fn step_decode_round(&mut self) {
        for lane_idx in 0..self.slots.len() {
            let is_ready = self.slots[lane_idx]
                .as_ref()
                .is_some_and(|a| a.sched.is_decode_ready());
            if !is_ready {
                continue;
            }
            let active = self.slots[lane_idx].as_mut().unwrap();
            if let Err(err) = decode_one_lane(
                active,
                &self.ctx,
                &self.stream,
                &self.model,
                &self.ngram,
                &mut self.calibration,
                &self.shared.stats,
                self.opts.apply_ablate_default,
            ) {
                let taken = self.slots[lane_idx].take().unwrap();
                if let Some(sr) = taken.pinned_snap {
                    self.prefix_index.unpin_path(sr);
                }
                self.scheduler.finished(taken.sched.id);
                let _ = taken.done_tx.send(Err(err));
            }
        }
    }

    fn retire_finished(&mut self) {
        for idx in 0..self.slots.len() {
            let fin = self.slots[idx]
                .as_ref()
                .is_some_and(|a| a.sched.is_model_finished());
            if !fin {
                continue;
            }
            let a = self.slots[idx].take().unwrap();
            if let Some(sr) = a.pinned_snap {
                self.prefix_index.unpin_path(sr);
            }
            self.scheduler.finished(a.sched.id);
            let completion_count = a.generated.len() as u32;
            let stop_hit = (!a.req.stop.ignore_eos
                && a.generated
                    .last()
                    .is_some_and(|t| a.req.stop.eos_tokens.contains(t)))
                || a.req
                    .stop
                    .stop_sequences
                    .iter()
                    .any(|s| !s.is_empty() && a.generated.ends_with(s));
            let finish_reason = if stop_hit {
                FinishReason::Stop
            } else {
                FinishReason::Length
            };

            self.ngram.ingest_history(&a.full_hist);
            let min_p = infernix_core::tuning::active_tuning()
                .runtime
                .prefix_min_tokens
                .max(2);
            if a.req.allow_prefix_reuse
                && a.lane_state.past_len() >= min_p
                && let Ok(snap) = a.lane_state.capture_snapshot(&self.stream)
            {
                let snap_len = snap.past_len.min(a.full_hist.len());
                if snap_len >= min_p
                    && let Ok(sref) = self.prefix_index.publish_snapshot(
                        &a.full_hist[..snap_len],
                        &[],
                        SnapshotKind::Endpoint,
                        (snap_len.div_ceil(PAGED_KV_PAGE_SIZE as usize)).max(1) as u32,
                    )
                {
                    let now_ms = PrefixCacheIndex::now_epoch_ms();
                    match finish_reason {
                        FinishReason::ToolCalls => {
                            self.prefix_index.hold_for_tool_call(sref, now_ms);
                        }
                        FinishReason::Stop => {
                            if a.req.compiled_grammar.is_some()
                                || !a.req.stop.stop_sequences.is_empty()
                            {
                                self.prefix_index.hold_for_tool_call(sref, now_ms);
                            } else {
                                self.prefix_index.hold_for_next_turn(sref, now_ms);
                            }
                        }
                        _ => {}
                    }
                    self.snapshots.insert(sref, snap);
                }
            }

            self.shared.stats.lock().unwrap().completed_requests += 1;
            self.lane_pool.push(a.lane_state);
            let _ = a.done_tx.send(Ok(GenerationResult {
                tokens: a.generated,
                logprobs: a.logprobs,
                finish_reason,
                prompt_tokens: a.req.prompt_tokens.len() as u32,
                cached_prefix_tokens: a.cached_prefix_tokens,
                completion_tokens: completion_count,
                spec_proposed_tokens: a.spec_proposed,
                spec_accepted_tokens: a.spec_accepted,
            }));
        }
    }

    fn fail_all_with(&mut self, err: &RuntimeError) {
        let msg = err.to_string();
        for slot in &mut self.slots {
            if let Some(a) = slot.take() {
                let _ = a
                    .done_tx
                    .send(Err(RuntimeError::InvalidOptions(msg.clone())));
            }
        }
        let mut q = self.shared.queue.lock().unwrap();
        while let Some(g) = q.fresh.pop_front() {
            let _ = g
                .done_tx
                .send(Err(RuntimeError::InvalidOptions(msg.clone())));
        }
        while let Some(s) = q.score_jobs.pop_front() {
            let _ = s
                .done_tx
                .send(Err(RuntimeError::InvalidOptions(msg.clone())));
        }
        while let Some(l) = q.logits_jobs.pop_front() {
            let _ = l
                .done_tx
                .send(Err(RuntimeError::InvalidOptions(msg.clone())));
        }
    }
}
