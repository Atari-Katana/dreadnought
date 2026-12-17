//! Thread-safe `Engine` lifecycle, `Engine::plan()`, request submission/cancellation,
//! causal scoring, and graceful shutdown (`runtime/engine/engine.cpp`).

use std::collections::VecDeque;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::Receiver;
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

use infernix_core::cuda::{CudaContext, inspect_device};
use infernix_core::host_system::{host_memory_snapshot, query_vram_budget};
use infernix_models::load_options::LoadOptions;
use infernix_models::registry::architecture_name;

use crate::engine_worker::EngineWorkerState;
use crate::error::{RuntimeError, RuntimeResult};
use crate::kv_capacity::{
    SequenceCapacityCurve, plan_ram_totals, planned_start_device_bytes, resolve_kv_capacity,
};
use crate::model_program::inspect_artifact_metadata;
use crate::types::{
    EngineOptions, EnginePlan, EnginePlanGpu, EnginePlanRam, EnginePlanVram, GenerationRequest,
    GenerationResult, GenerationTokenEvent, MAX_CONCURRENCY, ModelMetadata, RuntimeStats,
    ScoreOptions, ScoreResult, SlotSnapshot,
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

pub struct GenerationHandle {
    pub request_id: u64,
    cancelled: Arc<AtomicBool>,
    rx: Receiver<RuntimeResult<GenerationResult>>,
}

impl GenerationHandle {
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }

    pub fn wait(self) -> RuntimeResult<GenerationResult> {
        self.rx.recv().map_err(|_| RuntimeError::ShuttingDown)?
    }
}

/// Asynchronous multi-lane inference & scoring engine managing a bound CUDA worker thread.
pub struct Engine {
    opts: EngineOptions,
    metadata: ModelMetadata,
    shared: Arc<WorkerShared>,
    next_id: AtomicU64,
    worker: Mutex<Option<JoinHandle<()>>>,
}

impl Engine {
    /// Inspects hardware VRAM/RAM + artifact geometry to predict exact residency and KV limits.
    pub fn plan(artifact_path: &Path, opts: &EngineOptions) -> RuntimeResult<EnginePlan> {
        let dev_info = inspect_device(opts.device_ordinal)?;
        let ctx = CudaContext::new(opts.device_ordinal)?;
        let vram_snap = query_vram_budget(&ctx)?;
        let host_snap = host_memory_snapshot()?;
        let meta = inspect_artifact_metadata(artifact_path)?;

        let (placement, kv_page_group_bytes, gdn_state_bytes) =
            infernix_artifact::reader::ArtifactReader::open(artifact_path)
                .ok()
                .map(|r| {
                    let dir = r.directory();
                    let pl = infernix_models::weight_placement::plan_text_weight_placement(
                        dir,
                        vram_snap.device_free,
                        false,
                        false,
                    );
                    let cfg = dir.components.get("text").map(|c| &c.config);
                    let kv_page = cfg
                        .and_then(|cfg| {
                            let hd = cfg
                                .get("head_dim")?
                                .as_i64()
                                .and_then(|h| i32::try_from(h).ok())?;
                            if hd <= 0 {
                                return None;
                            }
                            let layout = infernix_core::kv_format::paged_kv_storage_layout(
                                opts.kv_format,
                                hd,
                            )
                            .ok()?;
                            let nkv = cfg.get("num_key_value_heads")?.as_u64()? as usize;
                            let attn_layers = cfg
                                .get("layer_types")
                                .and_then(|v| v.as_array())
                                .map(|arr| {
                                    arr.iter()
                                        .filter(|t| t.as_str() == Some("full_attention"))
                                        .count()
                                })
                                .unwrap_or_else(|| {
                                    cfg.get("num_hidden_layers")
                                        .and_then(|v| v.as_u64())
                                        .unwrap_or(1) as usize
                                })
                                .max(1);
                            Some(attn_layers * nkv * 64 * layout.physical_bytes_per_token_head())
                        })
                        .unwrap_or(4 << 20);
                    let gdn_bytes = cfg
                        .and_then(|cfg| {
                            let lin_layers = cfg
                                .get("layer_types")
                                .and_then(|v| v.as_array())?
                                .iter()
                                .filter(|t| t.as_str() == Some("linear_attention"))
                                .count();
                            let vh = cfg.get("linear_num_value_heads")?.as_u64()? as usize;
                            let kd = cfg.get("linear_key_head_dim")?.as_u64()? as usize;
                            let vd = cfg.get("linear_value_head_dim")?.as_u64()? as usize;
                            Some(lin_layers * vh * kd * vd * 4)
                        })
                        .unwrap_or(0);
                    (pl, kv_page, gdn_bytes)
                })
                .unwrap_or((
                    infernix_models::weight_placement::WeightPlacementPlan {
                        device_bytes: meta.weights_bytes,
                        host_bytes: 0,
                        skipped_vision_bytes: 0,
                        host_embedding: false,
                        embed_object_id: None,
                        host_mapped_ids: Vec::new(),
                    },
                    4 << 20,
                    0,
                ));

        let rt_tun = infernix_core::tuning::active_tuning().runtime.clone();
        let curve = SequenceCapacityCurve {
            main_page_tokens: 64,
            minimum_main_page_groups: 1,
            maximum_main_page_groups: (meta.max_position_embeddings / 64).max(1),
            minimum_device_reservation_bytes: (rt_tun.min_device_reservation_bytes as usize)
                + gdn_state_bytes,
            bytes_per_additional_main_page_group: kv_page_group_bytes,
        };
        let planned_dev_weights = planned_start_device_bytes(&[placement.device_bytes]);
        let budget_margin = infernix_core::host_system::past_budget_margin_bytes() as usize;
        let free_after_weights = (vram_snap.device_free as usize)
            .saturating_sub(planned_dev_weights as usize)
            .saturating_sub(budget_margin);
        let headroom = rt_tun.auto_kv_headroom_bytes as usize;

        let mut plan = EnginePlan {
            arch: Some(architecture_name(meta.arch).to_owned()),
            fits: true,
            error: None,
            gpu: EnginePlanGpu {
                name: dev_info.name,
                total_bytes: vram_snap.device_total,
                free_bytes: vram_snap.device_free,
                budget_bytes: None,
            },
            vram: EnginePlanVram {
                weights_bytes: placement.device_bytes,
                minimum_reservation_bytes: curve.minimum_device_reservation_bytes,
                bytes_per_page_group: curve.bytes_per_additional_main_page_group,
                page_group_tokens: curve.main_page_tokens,
                headroom_bytes: headroom,
                ..EnginePlanVram::default()
            },
            ram: EnginePlanRam {
                total_bytes: host_snap.total_physical,
                available_bytes: host_snap.available_physical,
                ram_free_bytes: opts.ram_free_bytes,
                planned_bytes: 0,
                left_bytes: 0,
            },
        };

        match resolve_kv_capacity(opts.kv_capacity, &curve, free_after_weights, headroom) {
            Ok(res) => {
                plan.vram.kv_tokens = res.resolved_tokens;
                plan.vram.planned_bytes =
                    planned_dev_weights + res.runtime_reservation_bytes as u64;
                plan.vram.left_bytes =
                    (vram_snap.device_free).saturating_sub(plan.vram.planned_bytes);
            }
            Err(e) => {
                plan.fits = false;
                plan.error = Some(e.to_string());
            }
        }
        plan_ram_totals(&mut plan, placement.host_bytes);
        Ok(plan)
    }

    /// Loads model weights on the CUDA worker thread and starts the scheduling/decode loop.
    pub fn start(mut opts: EngineOptions) -> RuntimeResult<Self> {
        if opts.concurrency == 0 || opts.concurrency > MAX_CONCURRENCY {
            return Err(RuntimeError::InvalidOptions(format!(
                "concurrency must be in 1..={MAX_CONCURRENCY}, got {}",
                opts.concurrency
            )));
        }
        opts.decision_lanes = opts.decision_lanes.min(opts.concurrency.saturating_sub(1));
        if opts.max_queued == 0 {
            return Err(RuntimeError::InvalidOptions(
                "max_queued must be >= 1".into(),
            ));
        }
        let load_opts = LoadOptions {
            purpose: opts.purpose,
            lora: opts.lora.clone(),
            ablate: opts.ablate.clone(),
            reference_kv: opts.kv_format,
            speculative: opts.speculative.backend,
            proposal_head: opts.speculative.proposal_head,
            draft_model: opts.speculative.draft_model.clone(),
            beacon_adapter: opts.beacon.adapter_path.clone(),
            beacon_interval: opts.beacon.interval,
            beacon_ratio: opts.beacon.ratio,
            kv_sink_tokens: opts.beacon.kv_sink_tokens,
            kv_window_tokens: opts.beacon.kv_window_tokens,
            ..LoadOptions::default()
        };
        let shared = Arc::new(WorkerShared {
            queue: Mutex::new(WorkerQueue {
                stopping: false,
                fresh: VecDeque::new(),
                score_jobs: VecDeque::new(),
                logits_jobs: VecDeque::new(),
            }),
            cv: Condvar::new(),
            stats: Mutex::new(RuntimeStats::default()),
            slots_snapshot: Mutex::new(
                (0..opts.concurrency.clamp(1, MAX_CONCURRENCY))
                    .map(|l| SlotSnapshot {
                        lane: l,
                        ..SlotSnapshot::default()
                    })
                    .collect(),
            ),
        });
        let max_seq = match opts.max_context_tokens {
            Some(m) => m as usize,
            None => match opts.kv_capacity.mode {
                crate::types::KvCapacityMode::Explicit => opts.kv_capacity.explicit_tokens as usize,
                crate::types::KvCapacityMode::Automatic => {
                    infernix_core::tuning::active_tuning()
                        .runtime
                        .kv_auto_max_context_fallback as usize
                }
            },
        };
        let (handle, metadata) =
            EngineWorkerState::spawn(opts.clone(), load_opts, max_seq, Arc::clone(&shared))?;

        Ok(Self {
            opts,
            metadata,
            shared,
            next_id: AtomicU64::new(1),
            worker: Mutex::new(Some(handle)),
        })
    }

    pub fn submit(
        &self,
        req: GenerationRequest,
        on_token: Option<TokenCallback>,
    ) -> RuntimeResult<GenerationHandle> {
        if req.prompt_tokens.is_empty() {
            return Err(RuntimeError::InvalidOptions(
                "generation request prompt_tokens cannot be empty".into(),
            ));
        }
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let cancelled = Arc::new(AtomicBool::new(false));
        let (tx, rx) = std::sync::mpsc::channel();
        {
            let mut q = self.shared.queue.lock().unwrap();
            if q.stopping {
                return Err(RuntimeError::ShuttingDown);
            }
            if q.fresh.len() >= self.opts.max_queued {
                return Err(RuntimeError::QueueFull(self.opts.max_queued));
            }
            let item = QueuedGeneration {
                id,
                admission_bypasses: 0,
                req,
                cancelled: Arc::clone(&cancelled),
                on_token,
                done_tx: tx,
            };
            if item.req.decision {
                let mut at = q.fresh.len();
                while at > 0 && !q.fresh[at - 1].req.decision {
                    at -= 1;
                }
                q.fresh.insert(at, item);
            } else {
                q.fresh.push_back(item);
            }
        }
        self.shared.cv.notify_all();
        Ok(GenerationHandle {
            request_id: id,
            cancelled,
            rx,
        })
    }

    pub fn generate(&self, req: GenerationRequest) -> RuntimeResult<GenerationResult> {
        self.submit(req, None)?.wait()
    }

    pub fn score(
        &self,
        tokens: Vec<i32>,
        first_target: usize,
        opts: ScoreOptions,
    ) -> RuntimeResult<ScoreResult> {
        let (tx, rx) = std::sync::mpsc::channel();
        {
            let mut q = self.shared.queue.lock().unwrap();
            if q.stopping {
                return Err(RuntimeError::ShuttingDown);
            }
            q.score_jobs.push_back(ScoreJob {
                tokens,
                first_target,
                apply_ablate: opts.apply_ablate,
                done_tx: tx,
            });
        }
        self.shared.cv.notify_all();
        rx.recv().map_err(|_| RuntimeError::ShuttingDown)?
    }

    pub fn next_token_logits(
        &self,
        tokens: Vec<i32>,
        apply_ablate: bool,
    ) -> RuntimeResult<Vec<f32>> {
        let (tx, rx) = std::sync::mpsc::channel();
        {
            let mut q = self.shared.queue.lock().unwrap();
            if q.stopping {
                return Err(RuntimeError::ShuttingDown);
            }
            q.logits_jobs.push_back(LogitsJob {
                tokens,
                apply_ablate,
                done_tx: tx,
            });
        }
        self.shared.cv.notify_all();
        rx.recv().map_err(|_| RuntimeError::ShuttingDown)?
    }

    pub fn metadata(&self) -> &ModelMetadata {
        &self.metadata
    }

    pub fn options(&self) -> &EngineOptions {
        &self.opts
    }

    pub fn is_available(&self) -> bool {
        !self.shared.queue.lock().unwrap().stopping
    }

    pub fn slots_snapshot(&self) -> Vec<SlotSnapshot> {
        self.shared.slots_snapshot.lock().unwrap().clone()
    }

    pub fn stats(&self) -> RuntimeStats {
        *self.shared.stats.lock().unwrap()
    }

    pub fn shutdown(&self) {
        {
            let mut q = self.shared.queue.lock().unwrap();
            q.stopping = true;
        }
        self.shared.cv.notify_all();
        if let Some(h) = self.worker.lock().unwrap().take() {
            let _ = h.join();
        }
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        self.shutdown();
    }
}
