use crate::protocol::{TelemetrySnapshot, TokenizerCodec};
use crate::schema_cache::SchemaFsmCache;
use crossbeam_channel::{unbounded, Sender};
use dreadnought_autotune::{
    AutotuneEngine, KernelBenchRunner, KernelTileConfig, TunableOpKind, TuningKey,
};
use dreadnought_core::{EngineState, MappedWeights, Result};
use dreadnought_kernels::{
    apply_vocab_bitmask_in_place, PtxHotRegistry, SlabMemoryMover, WeightArena,
};
use dreadnought_radix::RadixCache;
use dreadnought_rsi::{SandboxReplayRunner, TraceRingBuffer, WorkloadTrace};
use dreadnought_sched::{
    BatchOutput, BatchPlan, FinishReason, GpuBatchExecutor, InferenceRequest, OverlapRuntime,
    SampledToken, SamplingParams, ScheduledKind, SchedulerConfig, TokenDelta, VocabBitmask,
};
use dreadnought_speculate::{
    DraftModelRunner, SpecDecodeRequest, SpeculativeDecodeEngine, SpeculativeTelemetry,
    TargetTreeRunner,
};
use dreadnought_warden::{IdleWarden, WardenMetrics};
use smallvec::SmallVec;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

/// Optional loaded target + draft VRAM weight arenas mapped zero-copy from `.gguf` / `.safetensors`.
pub struct LoadedModelArenas {
    pub target_arena: WeightArena,
    pub draft_arena: Option<WeightArena>,
    pub model_arch_hash: u64,
}

impl LoadedModelArenas {
    pub fn load_paths(
        target_path: &Path,
        draft_path: Option<&Path>,
    ) -> std::result::Result<Self, dreadnought_kernels::KernelError> {
        let target_mmap = MappedWeights::open(target_path)?;
        let target_arena = WeightArena::upload_from_mmap(&target_mmap)?;
        let draft_arena = match draft_path {
            Some(dp) => {
                let draft_mmap = MappedWeights::open(dp)?;
                Some(WeightArena::upload_from_mmap(&draft_mmap)?)
            }
            None => None,
        };
        let model_arch_hash = (target_mmap.total_tensor_bytes() as u64) ^ 0xD8EA_D100_0001_u64;
        Ok(Self {
            target_arena,
            draft_arena,
            model_arch_hash,
        })
    }

    #[cfg(feature = "cuda")]
    pub fn load_paths_cuda(
        device: &Arc<cudarc::driver::CudaDevice>,
        target_path: &Path,
        draft_path: Option<&Path>,
    ) -> std::result::Result<Self, dreadnought_kernels::KernelError> {
        let target_mmap = MappedWeights::open(target_path)?;
        let target_arena = WeightArena::upload_from_mmap_cuda(&target_mmap, device)?;
        let draft_arena = match draft_path {
            Some(dp) => {
                let draft_mmap = MappedWeights::open(dp)?;
                Some(WeightArena::upload_from_mmap_cuda(&draft_mmap, device)?)
            }
            None => None,
        };
        let model_arch_hash = (target_mmap.total_tensor_bytes() as u64) ^ 0xD8EA_D100_0001_u64;
        Ok(Self {
            target_arena,
            draft_arena,
            model_arch_hash,
        })
    }
}

/// Integrated GPU + Speculative batch executor driving `OverlapRuntime`, `AutotuneEngine`,
/// `SpeculativeDecodeEngine`, and `TraceRingBuffer`.
pub struct DreadnoughtBatchExecutor<
    D: DraftModelRunner,
    T: TargetTreeRunner,
    B: KernelBenchRunner,
> {
    pub vocab_size: usize,
    pub model_arch_hash: u64,
    pub spec_engine: Arc<SpeculativeDecodeEngine<D, T>>,
    pub autotuner: Arc<AutotuneEngine<B>>,
    pub ptx_registry: Arc<PtxHotRegistry>,
    pub trace_ring: Arc<TraceRingBuffer>,
    pub trace_seq: AtomicU64,
}

impl<
        D: DraftModelRunner + 'static,
        T: TargetTreeRunner + 'static,
        B: KernelBenchRunner + 'static,
    > GpuBatchExecutor for DreadnoughtBatchExecutor<D, T, B>
{
    type InFlightTicket = BatchOutput;

    fn launch_async(&self, _slot_idx: usize, plan: &BatchPlan) -> Result<Self::InFlightTicket> {
        if plan.is_empty() {
            return Ok(BatchOutput {
                step_id: plan.step_id,
                sampled: Vec::new(),
            });
        }

        let max_seq_kv = plan
            .sequences
            .iter()
            .map(|s| s.seq_kv_len as usize)
            .max()
            .unwrap_or(64);
        let tune_key = TuningKey::new_bucketed(
            self.autotuner.hardware_signature(),
            self.model_arch_hash,
            TunableOpKind::SpeculativeTreeAttention,
            plan.input_tokens.len(),
            max_seq_kv,
            dreadnought_core::DType::F16,
        );
        let _tile: KernelTileConfig = self.autotuner.resolve_tile(&tune_key);

        let decoded_masks: Vec<Option<VocabBitmask>> = if plan.vocab_bitmask_words.is_empty() {
            Vec::new()
        } else {
            plan.sequences
                .iter()
                .map(|seq| {
                    if seq.emits_sample && matches!(seq.kind, ScheduledKind::DecodeStep) {
                        seq.bitmask_row.map(|row| {
                            let s = (row as usize) * plan.bitmask_stride_words;
                            let e = s + plan.bitmask_stride_words;
                            VocabBitmask::from_words(
                                &plan.vocab_bitmask_words[s..e],
                                self.vocab_size,
                            )
                        })
                    } else {
                        None
                    }
                })
                .collect()
        };

        let mut sampled = Vec::with_capacity(plan.sequences.len());
        let mut spec_reqs = Vec::with_capacity(plan.sequences.len());
        let mut prefill_seqs: Vec<(usize, Vec<f32>)> = Vec::new();

        let active_seq_ids: SmallVec<[u64; 16]> = plan.sequences.iter().map(|s| s.seq_id).collect();
        self.spec_engine
            .target()
            .retain_active_sequences(&active_seq_ids);
        self.spec_engine
            .drafter()
            .retain_active_draft_sequences(&active_seq_ids);

        let spec_enabled = self.spec_engine.is_spec_enabled();

        for (seq_idx, seq) in plan.sequences.iter().enumerate() {
            match seq.kind {
                ScheduledKind::DecodeStep => {
                    if !seq.emits_sample {
                        continue;
                    }
                    let root_tok = plan.input_tokens[seq.token_offset as usize];
                    spec_reqs.push(SpecDecodeRequest {
                        seq_id: seq.seq_id,
                        root_token_id: root_tok,
                        prefix_kv_len: seq.seq_kv_len.saturating_sub(1),
                        temperature: seq.temperature,
                        bitmask: decoded_masks.get(seq_idx).and_then(|m| m.as_ref()),
                    });
                }
                ScheduledKind::PrefillChunk { is_last_chunk } => {
                    let start = seq.token_offset as usize;
                    let count = seq.num_tokens as usize;
                    let chunk_start_pos = seq.seq_kv_len.saturating_sub(seq.num_tokens);
                    let need_logits = is_last_chunk && seq.emits_sample;
                    let chunk_tokens = &plan.input_tokens[start..start + count];
                    if need_logits && seq.bitmask_row.is_none() && seq.temperature <= 1e-5 {
                        let chosen = self.spec_engine.target().prefill_tokens_greedy(
                            seq.seq_id,
                            chunk_start_pos,
                            chunk_tokens,
                        )?;
                        if spec_enabled {
                            self.spec_engine.drafter().prefill_draft_tokens(
                                seq.seq_id,
                                chunk_start_pos,
                                chunk_tokens,
                            )?;
                        }
                        sampled.push(SampledToken::single(seq.seq_id, chosen));

                        let trace_id = self.trace_seq.fetch_add(1, Ordering::Relaxed);
                        if trace_id.is_multiple_of(4) {
                            let mut anchors = SmallVec::new();
                            anchors.push((chosen, 0.0f32));
                            self.trace_ring.record(WorkloadTrace {
                                trace_id,
                                prompt_tokens: chunk_tokens.to_vec(),
                                target_decode_steps: 16,
                                observed_alpha: self
                                    .spec_engine
                                    .telemetry()
                                    .acceptance_rate_alpha()
                                    as f32,
                                golden_logit_anchors: anchors,
                            });
                        }
                    } else {
                        let last_logits = self.spec_engine.target().prefill_tokens(
                            seq.seq_id,
                            chunk_start_pos,
                            chunk_tokens,
                            need_logits,
                        )?;
                        if spec_enabled {
                            self.spec_engine.drafter().prefill_draft_tokens(
                                seq.seq_id,
                                chunk_start_pos,
                                chunk_tokens,
                            )?;
                        }
                        if need_logits {
                            prefill_seqs.push((
                                seq_idx,
                                last_logits.unwrap_or_else(|| vec![0.0f32; self.vocab_size]),
                            ));
                        }
                    }
                }
            }
        }

        if !prefill_seqs.is_empty() {
            for (seq_idx, mut logits_vec) in prefill_seqs {
                let seq = &plan.sequences[seq_idx];
                if seq.bitmask_row.is_some() {
                    apply_vocab_bitmask_in_place(
                        &mut logits_vec,
                        self.vocab_size,
                        &plan.vocab_bitmask_words,
                        plan.bitmask_stride_words,
                        &[seq.bitmask_row],
                    )
                    .map_err(|_| {
                        dreadnought_core::DreadnoughtError::ShapeMismatch {
                            expected: vec![self.vocab_size],
                            actual: vec![logits_vec.len()],
                        }
                    })?;
                }
                let chosen = argmax_slice(&logits_vec);
                sampled.push(SampledToken::single(seq.seq_id, chosen));

                let trace_id = self.trace_seq.fetch_add(1, Ordering::Relaxed);
                if trace_id.is_multiple_of(4) {
                    let start = seq.token_offset as usize;
                    let end = start + (seq.num_tokens as usize);
                    let mut anchors = SmallVec::new();
                    anchors.push((chosen, logits_vec[chosen as usize]));
                    self.trace_ring.record(WorkloadTrace {
                        trace_id,
                        prompt_tokens: plan.input_tokens[start..end].to_vec(),
                        target_decode_steps: 16,
                        observed_alpha: self
                            .spec_engine
                            .telemetry()
                            .acceptance_rate_alpha()
                            as f32,
                        golden_logit_anchors: anchors,
                    });
                }
            }
        }

        if !spec_reqs.is_empty() {
            let spec_outcomes = self.spec_engine.step_decode_batch(&spec_reqs)?;
            for out in spec_outcomes {
                if let Some(st) = SampledToken::from_emitted(out.seq_id, &out.emitted_tokens) {
                    sampled.push(st);
                }
            }
        }

        Ok(BatchOutput {
            step_id: plan.step_id,
            sampled,
        })
    }

    fn synchronize(&self, ticket: Self::InFlightTicket) -> Result<BatchOutput> {
        Ok(ticket)
    }
}

fn argmax_slice(logits: &[f32]) -> u32 {
    let mut best_idx = 0u32;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &val) in logits.iter().enumerate() {
        if val > best_val {
            best_val = val;
            best_idx = idx as u32;
        }
    }
    best_idx
}

pub trait AutotuneStatsProvider: Send + Sync {
    fn cached_buckets(&self) -> usize;
    fn pending_misses(&self) -> usize;
}

impl<B: KernelBenchRunner + 'static> AutotuneStatsProvider for AutotuneEngine<B> {
    fn cached_buckets(&self) -> usize {
        self.cached_bucket_count()
    }
    fn pending_misses(&self) -> usize {
        self.pending_miss_count()
    }
}

/// Explicit runtime identity for `/health` reporting.
#[derive(Clone, Debug, serde::Serialize)]
pub struct ModelIdentity {
    pub target_model: Option<String>,
    pub draft_model: Option<String>,
    /// One of `"active"`, `"target_only"`, `"disabled"`, or `"unavailable"`.
    pub speculation_status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub speculation_reason: Option<String>,
}

impl Default for ModelIdentity {
    fn default() -> Self {
        Self {
            target_model: None,
            draft_model: None,
            speculation_status: "target_only".to_string(),
            speculation_reason: None,
        }
    }
}

/// Shared cloneable handle injected into Axum handlers and the Unix Domain Socket listener.
#[derive(Clone)]
pub struct ServerHandle {
    pub ingress_tx: Sender<InferenceRequest>,
    pub next_seq_id: Arc<AtomicU64>,
    pub tokenizer: Arc<dyn TokenizerCodec>,
    pub schema_cache: Arc<SchemaFsmCache>,
    pub engine_state: Arc<EngineState>,
    pub radix: RadixCache,
    pub spec_telemetry: Arc<SpeculativeTelemetry>,
    pub warden_metrics: Arc<WardenMetrics>,
    pub autotune_stats: Arc<dyn AutotuneStatsProvider>,
    pub model_identity: Arc<ModelIdentity>,
}

impl ServerHandle {
    pub fn submit_streaming(
        &self,
        prompt_tokens: Vec<u32>,
        sampling: SamplingParams,
        json_schema: Option<&serde_json::Value>,
    ) -> std::result::Result<(u64, mpsc::Receiver<TokenDelta>), String> {
        let grammar = match json_schema {
            Some(schema_val) => Some(
                self.schema_cache
                    .get_or_compile(schema_val, self.tokenizer.as_ref())
                    .map_err(|e| format!("Invalid JSON Schema: {e}"))?,
            ),
            None => None,
        };
        let seq_id = self.next_seq_id.fetch_add(1, Ordering::Relaxed);
        let (cb_tx, cb_rx) = unbounded::<TokenDelta>();
        let (async_tx, async_rx) = mpsc::channel::<TokenDelta>(64);

        self.ingress_tx
            .send(InferenceRequest {
                seq_id,
                prompt_tokens,
                sampling,
                grammar,
                response_tx: cb_tx,
            })
            .map_err(|_| "OverlapRuntime ingress channel closed".to_string())?;

        tokio::task::spawn_blocking(move || {
            while let Ok(delta) = cb_rx.recv() {
                let is_done = delta.finish_reason.is_some();
                if async_tx.blocking_send(delta).is_err() {
                    break;
                }
                if is_done {
                    break;
                }
            }
        });
        Ok((seq_id, async_rx))
    }

    pub fn telemetry_snapshot(&self) -> TelemetrySnapshot {
        let slab = self.radix.slab();
        TelemetrySnapshot {
            active_policy: (*self.engine_state.active_policy.load_full()).clone(),
            in_flight_requests: self.engine_state.in_flight_reqs.load(Ordering::Acquire),
            idle_seconds: self.engine_state.idle_duration().as_secs_f64(),
            kv_free_pages: slab.free_page_count(),
            kv_utilization_ratio: slab.utilization_ratio(),
            radix_cached_pages: self.radix.cached_page_count(),
            radix_hit_rate: self.radix.hit_rate(),
            speculative_mean_tokens_per_step: self.spec_telemetry.mean_tokens_per_step(),
            speculative_alpha: self.spec_telemetry.acceptance_rate_alpha(),
            autotune_cached_buckets: self.autotune_stats.cached_buckets(),
            autotune_pending_misses: self.autotune_stats.pending_misses(),
            fsm_cache_entries: self.schema_cache.len(),
            fsm_cache_hits: self.schema_cache.hit_count(),
            warden_cycles_completed: self
                .warden_metrics
                .cycles_completed
                .load(Ordering::Relaxed),
            warden_cycles_preempted: self
                .warden_metrics
                .cycles_preempted
                .load(Ordering::Relaxed),
            warden_engram_pages_warmed: self
                .warden_metrics
                .engram_pages_warmed
                .load(Ordering::Relaxed),
            warden_pages_compacted: self
                .warden_metrics
                .pages_compacted
                .load(Ordering::Relaxed),
            warden_buckets_autotuned: self
                .warden_metrics
                .buckets_autotuned
                .load(Ordering::Relaxed),
            warden_rsi_promotions: self.warden_metrics.rsi_promotions.load(Ordering::Relaxed),
        }
    }
}

/// Spawns the pinned `OverlapRuntime` OS thread and async `IdleWarden` 180s watchdog daemon.
pub fn spawn_full_engine<D, T, B, R>(
    sched_cfg: SchedulerConfig,
    radix: RadixCache,
    engine_state: Arc<EngineState>,
    tokenizer: Arc<dyn TokenizerCodec>,
    executor: Arc<DreadnoughtBatchExecutor<D, T, B>>,
    warden: Arc<IdleWarden<R, SlabMemoryMover>>,
    shutdown: CancellationToken,
) -> (ServerHandle, std::thread::JoinHandle<()>)
where
    D: DraftModelRunner + 'static,
    T: TargetTreeRunner + 'static,
    B: KernelBenchRunner + 'static,
    R: SandboxReplayRunner + 'static,
{
    let (ing_tx, ing_rx) = unbounded::<InferenceRequest>();
    let overlap_stop = Arc::new(AtomicBool::new(false));
    let overlap_stop_trigger = overlap_stop.clone();
    let shutdown_for_bridge = shutdown.clone();

    tokio::spawn(async move {
        shutdown_for_bridge.cancelled().await;
        overlap_stop_trigger.store(true, Ordering::Release);
    });

    let warden_bg = warden.clone();
    let warden_shutdown = shutdown.clone();
    tokio::spawn(async move {
        warden_bg.run_daemon(warden_shutdown).await;
    });

    let radix_for_sched = radix.clone();
    let state_for_sched = engine_state.clone();
    let exec_for_sched = executor.clone();
    let overlap_thread = std::thread::Builder::new()
        .name("dreadnought-overlap".into())
        .spawn(move || {
            let mut runtime = OverlapRuntime::new(
                sched_cfg,
                radix_for_sched,
                state_for_sched,
                ing_rx,
                overlap_stop,
            );
            if let Err(err) = runtime.run_loop(exec_for_sched.as_ref()) {
                tracing::error!(?err, "OverlapRuntime exited with error");
            }
        })
        .expect("failed to spawn dreadnought-overlap thread");

    let handle = ServerHandle {
        ingress_tx: ing_tx,
        next_seq_id: Arc::new(AtomicU64::new(1)),
        tokenizer,
        schema_cache: Arc::new(SchemaFsmCache::new(256)),
        engine_state,
        radix,
        spec_telemetry: executor.spec_engine.telemetry().clone(),
        warden_metrics: warden.metrics().clone(),
        autotune_stats: executor.autotuner.clone(),
        model_identity: Arc::new(ModelIdentity::default()),
    };
    (handle, overlap_thread)
}

pub fn format_finish_reason(r: FinishReason) -> &'static str {
    match r {
        FinishReason::MaxTokens => "length",
        FinishReason::StopToken | FinishReason::GrammarTerminal => "stop",
        FinishReason::Aborted => "abort",
    }
}
