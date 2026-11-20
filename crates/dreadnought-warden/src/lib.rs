pub mod engram;
pub mod qdrant_engram;

pub use engram::{
    EngramPrefixSource, EngramWarmManager, HotEngramPrefix, IdlePrefixWarmer, NoopKvPopulator,
    PrefixKvPopulator,
};
pub use qdrant_engram::{
    QdrantEngramAdapter, QdrantEngramConfig, QdrantPollError, QdrantPollerMetrics,
};

use dreadnought_autotune::{AutotuneEngine, KernelBenchRunner};
use dreadnought_core::{EngineState, PageRelocation, Result};
use dreadnought_radix::RadixCache;
use dreadnought_rsi::{EvolutionOutcome, RsiPipeline, SandboxReplayRunner};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;
use tokio_util::sync::CancellationToken;
use tracing::{debug, info, warn};

/// Object-safe bridge allowing `IdleWarden` to drive `AutotuneEngine<B>` without propagating `<B>`.
pub trait IdleBucketTuner: Send + Sync {
    fn pending_misses(&self) -> usize;
    fn tune_pending_batch(
        &self,
        max_buckets: usize,
        cancel: &CancellationToken,
    ) -> std::result::Result<usize, String>;
}

impl<B: KernelBenchRunner + 'static> IdleBucketTuner for AutotuneEngine<B> {
    #[inline]
    fn pending_misses(&self) -> usize {
        self.pending_miss_count()
    }

    fn tune_pending_batch(
        &self,
        max_buckets: usize,
        cancel: &CancellationToken,
    ) -> std::result::Result<usize, String> {
        self.drain_and_tune_misses(max_buckets, cancel)
            .map_err(|e| e.to_string())
    }
}

/// Hardware hook allowing `dreadnought-kernels` to execute asynchronous device-to-device
/// `cuMemcpyDtoDAsync` copies for physical KV pages relocated during slab compaction.
pub trait PhysicalVramMover: Send + Sync {
    fn execute_page_relocations(
        &self,
        relocations: &[PageRelocation],
        cancel: &CancellationToken,
    ) -> Result<usize>;
}

/// Zero-op mover used in CPU host-mock tests or when unified virtual addressing handles remaps.
pub struct NoopVramMover;

impl PhysicalVramMover for NoopVramMover {
    fn execute_page_relocations(
        &self,
        relocations: &[PageRelocation],
        cancel: &CancellationToken,
    ) -> Result<usize> {
        if cancel.is_cancelled() {
            return Ok(0);
        }
        Ok(relocations.len())
    }
}

#[derive(Clone, Debug)]
pub struct WardenConfig {
    /// Idle trigger duration before automatic maintenance starts (strictly 180s = 3 minutes by default).
    pub idle_threshold: Duration,
    /// Watchdog poll cadence.
    pub poll_interval: Duration,
    /// Target VRAM utilization ceiling after LRU leaf pruning (e.g. `0.75` = keep 25% free headroom).
    pub target_post_maint_utilization: f32,
    /// Top-K Engram prefixes to pre-warm and pin during Stage 1b.
    pub engram_top_k: usize,
    /// Hard cap on fraction of total `KvSlabAllocator` pages that Stage 1b may pin (default `0.25`).
    pub max_pinned_slab_fraction: f32,
    /// Maximum physical KV pages compacted per micro-batch (bounds preemption latency < 2 ms).
    pub compaction_batch_pages: usize,
    /// Maximum cold `(batch_bucket, seq_len_bucket)` kernel shapes tuned per maintenance cycle.
    pub max_autotune_buckets_per_cycle: usize,
    /// Maximum RSI evolution steps attempted per maintenance cycle.
    pub max_rsi_steps_per_cycle: usize,
}

impl Default for WardenConfig {
    fn default() -> Self {
        Self {
            idle_threshold: Duration::from_secs(180),
            poll_interval: Duration::from_secs(1),
            target_post_maint_utilization: 0.75,
            engram_top_k: 8,
            max_pinned_slab_fraction: 0.25,
            compaction_batch_pages: 16,
            max_autotune_buckets_per_cycle: 4,
            max_rsi_steps_per_cycle: 6,
        }
    }
}

#[derive(Default, Debug)]
pub struct WardenMetrics {
    pub cycles_started: AtomicU64,
    pub cycles_completed: AtomicU64,
    pub cycles_preempted: AtomicU64,
    pub pages_evicted: AtomicU64,
    pub engram_pages_warmed: AtomicU64,
    pub pages_compacted: AtomicU64,
    pub buckets_autotuned: AtomicU64,
    pub rsi_promotions: AtomicU64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CycleReport {
    Completed {
        evicted_pages: usize,
        engram_pages_warmed: usize,
        compacted_pages: usize,
        autotuned_buckets: usize,
        rsi_promotions: usize,
    },
    Preempted,
}

pub struct IdleWarden<R: SandboxReplayRunner, M: PhysicalVramMover = NoopVramMover> {
    config: WardenConfig,
    engine_state: Arc<EngineState>,
    radix: RadixCache,
    prefix_warmer: Option<Arc<dyn IdlePrefixWarmer>>,
    autotuner: Option<Arc<dyn IdleBucketTuner>>,
    rsi: Arc<RsiPipeline<R>>,
    vram_mover: Arc<M>,
    metrics: Arc<WardenMetrics>,
}

impl<R: SandboxReplayRunner + 'static, M: PhysicalVramMover + 'static> IdleWarden<R, M> {
    pub fn new(
        config: WardenConfig,
        engine_state: Arc<EngineState>,
        radix: RadixCache,
        rsi: Arc<RsiPipeline<R>>,
        vram_mover: Arc<M>,
    ) -> Self {
        Self {
            config,
            engine_state,
            radix,
            prefix_warmer: None,
            autotuner: None,
            rsi,
            vram_mover,
            metrics: Arc::new(WardenMetrics::default()),
        }
    }

    /// Attaches an `EngramWarmManager` (or custom `IdlePrefixWarmer`) to Stage 1b of the 180s idle loop.
    pub fn with_prefix_warmer(mut self, warmer: Arc<dyn IdlePrefixWarmer>) -> Self {
        self.prefix_warmer = Some(warmer);
        self
    }

    /// Attaches `AutotuneEngine<B>` (or any `IdleBucketTuner`) to Stage 3 of the 180s idle loop.
    pub fn with_autotuner(mut self, autotuner: Arc<dyn IdleBucketTuner>) -> Self {
        self.autotuner = Some(autotuner);
        self
    }

    #[inline]
    pub fn metrics(&self) -> &Arc<WardenMetrics> {
        &self.metrics
    }

    /// Long-running background daemon task. Enters maintenance automatically whenever
    /// `engine_state.idle_duration() >= config.idle_threshold` (180s) and yields immediately
    /// on `EngineState::mark_request_start()`.
    pub async fn run_daemon(&self, shutdown: CancellationToken) {
        let mut ticker = tokio::time::interval(self.config.poll_interval);
        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        let mut serviced_activity_epoch: Option<u64> = None;

        loop {
            tokio::select! {
                _ = shutdown.cancelled() => break,
                _ = ticker.tick() => {
                    if self.engine_state.idle_duration() < self.config.idle_threshold {
                        continue;
                    }
                    let current_epoch = self
                        .engine_state
                        .last_activity_epoch_ms
                        .load(Ordering::Acquire);
                    if serviced_activity_epoch == Some(current_epoch) {
                        continue;
                    }
                    match self.run_preemptible_cycle(&shutdown).await {
                        Ok(CycleReport::Completed {
                            evicted_pages,
                            engram_pages_warmed,
                            compacted_pages,
                            autotuned_buckets,
                            rsi_promotions,
                        }) => {
                            info!(
                                evicted_pages,
                                engram_pages_warmed,
                                compacted_pages,
                                autotuned_buckets,
                                rsi_promotions,
                                gen = self.engine_state.active_policy.load().generation,
                                "Dreadnought 180s idle maintenance cycle completed"
                            );
                            let more_misses_queued = self
                                .autotuner
                                .as_ref()
                                .is_some_and(|t| t.pending_misses() > 0);
                            if rsi_promotions == 0 && !more_misses_queued {
                                serviced_activity_epoch = Some(current_epoch);
                            }
                        }
                        Ok(CycleReport::Preempted) => {
                            debug!("Dreadnought maintenance cycle preempted by live request");
                        }
                        Err(err) => {
                            warn!(?err, "Warden maintenance error");
                        }
                    }
                }
            }
        }
    }

    pub async fn run_preemptible_cycle(
        &self,
        parent_shutdown: &CancellationToken,
    ) -> Result<CycleReport> {
        self.metrics.cycles_started.fetch_add(1, Ordering::Relaxed);
        let maint_cancel = parent_shutdown.child_token();
        let cancel_on_request = maint_cancel.clone();
        let state_for_watcher = self.engine_state.clone();

        let watcher = tokio::spawn(async move {
            state_for_watcher.wake_warden_preempt.notified().await;
            cancel_on_request.cancel();
        });

        if self.engine_state.in_flight_reqs.load(Ordering::Acquire) > 0 {
            maint_cancel.cancel();
        }

        let res = self.execute_stages(&maint_cancel).await;
        watcher.abort();

        match res {
            Ok(CycleReport::Preempted) => {
                self.metrics
                    .cycles_preempted
                    .fetch_add(1, Ordering::Relaxed);
                Ok(CycleReport::Preempted)
            }
            Ok(report) => {
                self.metrics
                    .cycles_completed
                    .fetch_add(1, Ordering::Relaxed);
                Ok(report)
            }
            Err(e) => Err(e),
        }
    }

    async fn execute_stages(&self, cancel: &CancellationToken) -> Result<CycleReport> {
        // --- Stage 1a: Stale Radix LRU Pruning ---
        if self.is_preempted(cancel) {
            return Ok(CycleReport::Preempted);
        }
        let mut evicted_pages = 0usize;
        let slab = self.radix.slab();
        let util = slab.utilization_ratio();
        if util > self.config.target_post_maint_utilization {
            let excess_ratio = util - self.config.target_post_maint_utilization;
            let to_prune =
                ((excess_ratio * slab.geometry().num_pages as f32).ceil() as usize).max(1);
            evicted_pages = self.radix.evict_lru_pages(to_prune)?;
            self.metrics
                .pages_evicted
                .fetch_add(evicted_pages as u64, Ordering::Relaxed);
        }
        tokio::task::yield_now().await;
        if self.is_preempted(cancel) {
            return Ok(CycleReport::Preempted);
        }

        // --- Stage 1b: Pre-Warm & Pin Top-Frequency Engram Prefixes ---
        let mut engram_pages_warmed = 0usize;
        if let Some(ref warmer) = self.prefix_warmer {
            if self.is_preempted(cancel) {
                return Ok(CycleReport::Preempted);
            }
            let total_slab_pages = self.radix.slab().geometry().num_pages;
            let pin_budget_pages = ((total_slab_pages as f32)
                * self.config.max_pinned_slab_fraction.clamp(0.0, 0.5))
            .floor() as usize;
            if self.config.engram_top_k > 0 && pin_budget_pages > 0 {
                let warmer_bg = warmer.clone();
                let radix_bg = self.radix.clone();
                let top_k = self.config.engram_top_k;
                let warm_cancel = cancel.clone();
                let warm_res = tokio::task::spawn_blocking(move || {
                    warmer_bg.warm_and_pin(&radix_bg, top_k, pin_budget_pages, &warm_cancel)
                })
                .await;
                match warm_res {
                    Ok(Ok((warmed, _pinned_count))) => {
                        engram_pages_warmed = warmed;
                        self.metrics
                            .engram_pages_warmed
                            .fetch_add(warmed as u64, Ordering::Relaxed);
                    }
                    Ok(Err(e)) => return Err(e),
                    Err(join_err) => warn!(?join_err, "Stage 1b Engram warmer panicked"),
                }
                tokio::task::yield_now().await;
                if self.is_preempted(cancel) {
                    return Ok(CycleReport::Preempted);
                }
            }
        }

        // --- Stage 2: Micro-batched Physical KV Slab Compaction & Radix Edge Remapping ---
        let mut compacted_pages = 0usize;
        loop {
            if self.is_preempted(cancel) {
                return Ok(CycleReport::Preempted);
            }
            let moves = self
                .radix
                .compact_and_remap(self.config.compaction_batch_pages);
            if moves.is_empty() {
                break;
            }
            let copied = self.vram_mover.execute_page_relocations(&moves, cancel)?;
            compacted_pages += copied;
            self.metrics
                .pages_compacted
                .fetch_add(copied as u64, Ordering::Relaxed);
            tokio::task::yield_now().await;
        }

        // --- Stage 3: Hardware Autotuner Cold-Bucket Sweep ---
        let mut autotuned_buckets = 0usize;
        if let Some(ref tuner) = self.autotuner {
            if self.is_preempted(cancel) {
                return Ok(CycleReport::Preempted);
            }
            if tuner.pending_misses() > 0 && self.config.max_autotune_buckets_per_cycle > 0 {
                let tuner_handle = tuner.clone();
                let max_buckets = self.config.max_autotune_buckets_per_cycle;
                let tune_cancel = cancel.clone();
                match tokio::task::spawn_blocking(move || {
                    tuner_handle.tune_pending_batch(max_buckets, &tune_cancel)
                })
                .await
                {
                    Ok(Ok(swept)) => {
                        autotuned_buckets = swept;
                        self.metrics
                            .buckets_autotuned
                            .fetch_add(swept as u64, Ordering::Relaxed);
                    }
                    Ok(Err(err)) => {
                        warn!(%err, "Autotuner store error during Stage 3 sweep");
                    }
                    Err(join_err) => {
                        warn!(?join_err, "Autotuner worker panicked");
                    }
                }
                if self.is_preempted(cancel) {
                    return Ok(CycleReport::Preempted);
                }
            }
        }

        // --- Stage 4: Preemptible RSI Evolution Loop ---
        let mut rsi_promotions = 0usize;
        for _ in 0..self.config.max_rsi_steps_per_cycle {
            if self.is_preempted(cancel) {
                return Ok(CycleReport::Preempted);
            }
            let rsi = self.rsi.clone();
            let state = self.engine_state.clone();
            let step_cancel = cancel.clone();
            let outcome =
                tokio::task::spawn_blocking(move || rsi.step_evolution(&state, &step_cancel))
                    .await
                    .unwrap_or(EvolutionOutcome::PreemptedOrEmpty);
            match outcome {
                EvolutionOutcome::Promoted { .. } => {
                    rsi_promotions += 1;
                    self.metrics.rsi_promotions.fetch_add(1, Ordering::Relaxed);
                }
                EvolutionOutcome::PreemptedOrEmpty => {
                    if self.is_preempted(cancel) {
                        return Ok(CycleReport::Preempted);
                    }
                    break;
                }
                EvolutionOutcome::RejectedParity { .. }
                | EvolutionOutcome::RejectedInsufficientGain { .. } => {}
            }
        }

        Ok(CycleReport::Completed {
            evicted_pages,
            engram_pages_warmed,
            compacted_pages,
            autotuned_buckets,
            rsi_promotions,
        })
    }

    #[inline]
    fn is_preempted(&self, cancel: &CancellationToken) -> bool {
        cancel.is_cancelled() || self.engine_state.in_flight_reqs.load(Ordering::Acquire) > 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dreadnought_autotune::{
        HardwareFingerprint, KernelTileConfig, SweepConfig, TunableOpKind, TuningKey,
    };
    use dreadnought_core::{DType, EnginePolicy, KvSlabAllocator, KvSlabGeometry, PageId};
    use dreadnought_rsi::{TraceReplaySample, TraceRingBuffer, WorkloadTrace};
    use parking_lot::Mutex;
    use smallvec::smallvec;

    struct FastOrSlowReplayRunner {
        step_delay: Duration,
    }

    impl SandboxReplayRunner for FastOrSlowReplayRunner {
        fn replay_trace(
            &self,
            policy: &EnginePolicy,
            trace: &WorkloadTrace,
            cancel: &CancellationToken,
        ) -> std::result::Result<TraceReplaySample, &'static str> {
            let slices = (self.step_delay.as_millis() / 5).max(1);
            for _ in 0..slices {
                if cancel.is_cancelled() {
                    return Err("preempted by live request");
                }
                if !self.step_delay.is_zero() {
                    std::thread::sleep(Duration::from_millis(5));
                }
            }
            let score = 100.0 + (policy.spec.tree_depth as f64) * 15.0;
            Ok(TraceReplaySample {
                measured_tps: score,
                candidate_logit_anchors: trace.golden_logit_anchors.clone(),
            })
        }
    }

    struct MockReplayRunner;
    impl SandboxReplayRunner for MockReplayRunner {
        fn replay_trace(
            &self,
            policy: &EnginePolicy,
            trace: &WorkloadTrace,
            cancel: &CancellationToken,
        ) -> std::result::Result<TraceReplaySample, &'static str> {
            if cancel.is_cancelled() {
                return Err("cancelled");
            }
            Ok(TraceReplaySample {
                measured_tps: 120.0 + (policy.spec.tree_depth as f64) * 10.0,
                candidate_logit_anchors: trace.golden_logit_anchors.clone(),
            })
        }
    }

    struct MockBenchRunner;
    impl KernelBenchRunner for MockBenchRunner {
        fn benchmark_tile(
            &self,
            _key: &TuningKey,
            cand: &KernelTileConfig,
            _warmup: usize,
            _timed: usize,
            cancel: &CancellationToken,
        ) -> std::result::Result<(f64, f64), &'static str> {
            if cancel.is_cancelled() {
                return Err("cancelled");
            }
            let latency_us = if cand.split_k == 4 { 12.0 } else { 40.0 };
            Ok((latency_us, 1000.0 / latency_us))
        }
    }

    fn build_warden_fixture(
        idle_threshold: Duration,
        replay_delay: Duration,
    ) -> (
        Arc<IdleWarden<FastOrSlowReplayRunner, NoopVramMover>>,
        Arc<EngineState>,
        RadixCache,
    ) {
        let geom = KvSlabGeometry {
            num_pages: 16,
            tokens_per_page: 4,
            num_layers: 2,
            num_kv_heads: 2,
            head_dim: 32,
            dtype: DType::F16,
        };
        let slab = Arc::new(KvSlabAllocator::new_host_mock(geom));
        let radix = RadixCache::new(slab);
        let mut init_policy = EnginePolicy::default();
        init_policy.spec.tree_depth = 2;
        let state = Arc::new(EngineState::new(init_policy.clone()));

        let ring = Arc::new(TraceRingBuffer::new(8));
        ring.record(WorkloadTrace {
            trace_id: 1,
            prompt_tokens: vec![1, 2, 3, 4],
            target_decode_steps: 16,
            observed_alpha: 0.8,
            golden_logit_anchors: smallvec![(7, 4.5)],
        });
        let rsi = Arc::new(RsiPipeline::new(
            &init_policy,
            ring,
            Arc::new(FastOrSlowReplayRunner {
                step_delay: replay_delay,
            }),
            None,
            2,
        ));
        let cfg = WardenConfig {
            idle_threshold,
            poll_interval: Duration::from_millis(20),
            compaction_batch_pages: 8,
            max_rsi_steps_per_cycle: 4,
            ..Default::default()
        };

        let warden = Arc::new(IdleWarden::new(
            cfg,
            state.clone(),
            radix.clone(),
            rsi,
            Arc::new(NoopVramMover),
        ));
        (warden, state, radix)
    }

    #[test]
    fn test_default_threshold_is_strictly_180_seconds() {
        assert_eq!(
            WardenConfig::default().idle_threshold,
            Duration::from_secs(180)
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn test_idle_trigger_compacts_vram_and_promotes_rsi_policy() {
        let (warden, state, radix) =
            build_warden_fixture(Duration::from_secs(180), Duration::from_millis(0));

        let scratch = radix.alloc_pages_or_evict(2).unwrap();
        let prompt = vec![10, 11, 12, 13, 14, 15, 16, 17];
        let cached = radix.alloc_pages_or_evict(2).unwrap();
        radix.insert(&prompt, &cached).unwrap();
        for p in cached {
            radix.slab().release_page(p).unwrap();
        }
        for p in scratch {
            radix.slab().release_page(p).unwrap();
        }

        let shutdown = CancellationToken::new();
        let report = warden.run_preemptible_cycle(&shutdown).await.unwrap();
        match report {
            CycleReport::Completed {
                compacted_pages,
                rsi_promotions,
                ..
            } => {
                assert_eq!(compacted_pages, 2);
                assert!(rsi_promotions >= 1);
            }
            CycleReport::Preempted => panic!("unexpected preemption"),
        }

        let lease = radix.acquire_prefix(&prompt);
        let mut pages = lease.block_table.to_vec();
        pages.sort();
        assert_eq!(pages, vec![PageId(0), PageId(1)]);
        assert!(state.active_policy.load().generation >= 1);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn test_instant_preemption_aborts_maintenance_on_request_arrival() {
        let (warden, state, _radix) =
            build_warden_fixture(Duration::from_millis(10), Duration::from_millis(80));
        let shutdown = CancellationToken::new();
        let warden_bg = warden.clone();
        let shutdown_bg = shutdown.clone();

        let cycle_handle = tokio::spawn(async move {
            warden_bg.run_preemptible_cycle(&shutdown_bg).await.unwrap()
        });

        tokio::time::sleep(Duration::from_millis(15)).await;
        let t0 = std::time::Instant::now();
        state.mark_request_start();
        let report = cycle_handle.await.unwrap();
        let preempt_latency = t0.elapsed();

        assert_eq!(report, CycleReport::Preempted);
        assert!(
            preempt_latency < Duration::from_millis(50),
            "Preemption took too long: {preempt_latency:?}"
        );
        assert_eq!(warden.metrics().cycles_preempted.load(Ordering::Relaxed), 1);
        state.mark_request_end();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn test_stage3_autotune_drains_misses_before_stage4_rsi() {
        let geom = KvSlabGeometry {
            num_pages: 16,
            tokens_per_page: 4,
            num_layers: 2,
            num_kv_heads: 2,
            head_dim: 32,
            dtype: DType::F16,
        };
        let radix = RadixCache::new(Arc::new(KvSlabAllocator::new_host_mock(geom)));
        let init_policy = EnginePolicy::default();
        let state = Arc::new(EngineState::new(init_policy.clone()));

        let hw = HardwareFingerprint::mock_rtx_5060_ti_16gb();
        let autotuner = Arc::new(
            AutotuneEngine::new(
                hw.clone(),
                SweepConfig {
                    warmup_iters: 1,
                    timed_iters: 2,
                    max_candidates_per_key: 32,
                },
                Arc::new(MockBenchRunner),
                None,
            )
            .unwrap(),
        );
        let key_short = TuningKey::new_bucketed(
            hw.signature_hash(),
            0xABCD,
            TunableOpKind::PagedDecodeAttention,
            2,
            1024,
            DType::F16,
        );
        let key_long = TuningKey::new_bucketed(
            hw.signature_hash(),
            0xABCD,
            TunableOpKind::PagedDecodeAttention,
            4,
            4096,
            DType::F16,
        );
        let _ = autotuner.resolve_tile(&key_short);
        let _ = autotuner.resolve_tile(&key_long);
        assert_eq!(autotuner.pending_miss_count(), 2);

        let ring = Arc::new(TraceRingBuffer::new(8));
        ring.record(WorkloadTrace {
            trace_id: 1,
            prompt_tokens: vec![1, 2, 3, 4],
            target_decode_steps: 8,
            observed_alpha: 0.75,
            golden_logit_anchors: smallvec![(9, 2.5)],
        });
        let rsi = Arc::new(RsiPipeline::new(
            &init_policy,
            ring,
            Arc::new(MockReplayRunner),
            None,
            1,
        ));
        let warden = IdleWarden::new(
            WardenConfig::default(),
            state,
            radix,
            rsi,
            Arc::new(NoopVramMover),
        )
        .with_autotuner(autotuner.clone());

        let report = warden
            .run_preemptible_cycle(&CancellationToken::new())
            .await
            .unwrap();
        match report {
            CycleReport::Completed {
                autotuned_buckets,
                rsi_promotions,
                ..
            } => {
                assert_eq!(autotuned_buckets, 2);
                assert!(rsi_promotions >= 1);
            }
            CycleReport::Preempted => panic!("unexpected preemption"),
        }

        assert_eq!(autotuner.pending_miss_count(), 0);
        assert_eq!(autotuner.resolve_tile(&key_short).split_k, 4);
        assert_eq!(autotuner.resolve_tile(&key_long).split_k, 4);
        assert_eq!(
            warden.metrics().buckets_autotuned.load(Ordering::Relaxed),
            2
        );
    }

    struct DynamicMockEngramSource {
        current_hot: Mutex<Vec<HotEngramPrefix>>,
    }

    impl EngramPrefixSource for DynamicMockEngramSource {
        fn top_hot_prefixes(&self, limit: usize) -> Vec<HotEngramPrefix> {
            self.current_hot.lock().iter().take(limit).cloned().collect()
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn test_stage1b_prewarms_pins_deduplicates_and_rotates_engram_prefixes() {
        let geom = KvSlabGeometry {
            num_pages: 16,
            tokens_per_page: 4,
            num_layers: 2,
            num_kv_heads: 2,
            head_dim: 32,
            dtype: DType::F16,
        };
        let radix = RadixCache::new(Arc::new(KvSlabAllocator::new_host_mock(geom)));
        let init_policy = EnginePolicy::default();
        let state = Arc::new(EngineState::new(init_policy.clone()));

        let engram_a = vec![1, 2, 3, 4, 5, 6, 7, 8, 101, 102, 103, 104];
        let engram_b = vec![1, 2, 3, 4, 5, 6, 7, 8, 201, 202, 203, 204];
        let engram_c = vec![1, 2, 3, 4, 5, 6, 7, 8, 301, 302, 303, 304];

        let source = Arc::new(DynamicMockEngramSource {
            current_hot: Mutex::new(vec![
                HotEngramPrefix {
                    engram_id: "nvsr_1895_lore".into(),
                    tokens: engram_a.clone(),
                    access_frequency: 95,
                },
                HotEngramPrefix {
                    engram_id: "bureau_routing".into(),
                    tokens: engram_b.clone(),
                    access_frequency: 60,
                },
            ]),
        });
        let warmer = Arc::new(EngramWarmManager::new(
            source.clone(),
            Arc::new(NoopKvPopulator),
        ));
        let rsi = Arc::new(RsiPipeline::new(
            &init_policy,
            Arc::new(TraceRingBuffer::new(4)),
            Arc::new(MockReplayRunner),
            None,
            1,
        ));
        let cfg = WardenConfig {
            engram_top_k: 2,
            max_pinned_slab_fraction: 0.50,
            ..Default::default()
        };

        let warden = IdleWarden::new(cfg, state, radix.clone(), rsi, Arc::new(NoopVramMover))
            .with_prefix_warmer(warmer);
        let shutdown = CancellationToken::new();

        let rep1 = warden.run_preemptible_cycle(&shutdown).await.unwrap();
        match rep1 {
            CycleReport::Completed {
                engram_pages_warmed,
                ..
            } => assert_eq!(engram_pages_warmed, 4),
            CycleReport::Preempted => panic!("unexpected preemption"),
        }
        assert_eq!(radix.cached_page_count(), 4);
        assert_eq!(radix.evict_lru_pages(10).unwrap(), 0);
        assert_eq!(radix.acquire_prefix(&engram_a).matched_token_len, 12);
        assert_eq!(radix.acquire_prefix(&engram_b).matched_token_len, 12);

        *source.current_hot.lock() = vec![
            HotEngramPrefix {
                engram_id: "nvsr_1895_lore".into(),
                tokens: engram_a.clone(),
                access_frequency: 110,
            },
            HotEngramPrefix {
                engram_id: "kokoro_prosody".into(),
                tokens: engram_c.clone(),
                access_frequency: 85,
            },
        ];

        let rep2 = warden.run_preemptible_cycle(&shutdown).await.unwrap();
        match rep2 {
            CycleReport::Completed {
                engram_pages_warmed,
                ..
            } => assert_eq!(engram_pages_warmed, 1),
            CycleReport::Preempted => panic!("unexpected preemption"),
        }

        let evicted = radix.evict_lru_pages(10).unwrap();
        assert_eq!(evicted, 1);
        assert_eq!(radix.acquire_prefix(&engram_a).matched_token_len, 12);
        assert_eq!(radix.acquire_prefix(&engram_c).matched_token_len, 12);
        assert_eq!(radix.acquire_prefix(&engram_b).matched_token_len, 8);
    }

    struct SimpleAsciiByteCodec;
    impl dreadnought_core::TokenizerCodec for SimpleAsciiByteCodec {
        fn encode(&self, text: &str) -> Vec<u32> {
            text.as_bytes().iter().map(|&b| b as u32).collect()
        }
        fn decode(&self, tokens: &[u32]) -> String {
            let b: Vec<u8> = tokens.iter().map(|&t| t as u8).collect();
            String::from_utf8_lossy(&b).into_owned()
        }
        fn vocab_size(&self) -> usize {
            256
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn test_qdrant_engram_adapter_polls_ranks_tiers_and_pins_stage1b() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let server_task = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut raw = Vec::with_capacity(2048);
            let mut chunk = [0u8; 1024];
            let header_end = loop {
                let n = sock.read(&mut chunk).await.unwrap();
                assert!(n > 0, "unexpected EOF before HTTP headers");
                raw.extend_from_slice(&chunk[..n]);
                if let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                    break pos;
                }
            };
            let headers = std::str::from_utf8(&raw[..header_end]).unwrap();
            assert!(headers.starts_with("POST /collections/archive_engrams/points/scroll HTTP/1.1"));
            let content_len: usize = headers
                .lines()
                .find_map(|l| {
                    let (k, v) = l.split_once(':')?;
                    k.eq_ignore_ascii_case("content-length")
                        .then(|| v.trim().parse::<usize>().ok())
                        .flatten()
                })
                .unwrap_or(0);
            while raw.len() < header_end + 4 + content_len {
                let n = sock.read(&mut chunk).await.unwrap();
                assert!(n > 0, "unexpected EOF before HTTP body");
                raw.extend_from_slice(&chunk[..n]);
            }
            let body: serde_json::Value =
                serde_json::from_slice(&raw[header_end + 4..header_end + 4 + content_len]).unwrap();
            assert_eq!(body["order_by"]["key"], "access_count");
            assert_eq!(body["order_by"]["direction"], "desc");

            let qdrant_json = serde_json::json!({
                "status": "ok",
                "result": {
                    "points": [
                        {
                            "id": "eng-working-noise",
                            "payload": {
                                "access_count": 80,
                                "tier": "working",
                                "token_ids": [201, 202, 203, 204]
                            }
                        },
                        {
                            "id": "eng-core-persona",
                            "payload": {
                                "access_count": 30,
                                "tier": "core",
                                "content": "ABCD"
                            }
                        }
                    ]
                }
            })
            .to_string();

            let chunk_header = format!("{:X}\r\n", qdrant_json.len());
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\n\
                 {chunk_header}{qdrant_json}\r\n0\r\n\r\n"
            );
            sock.write_all(resp.as_bytes()).await.unwrap();
            let _ = sock.shutdown().await;
        });

        let qcfg = QdrantEngramConfig {
            host_port: addr.to_string(),
            system_preamble_tokens: vec![1, 2, 3, 4, 5, 6, 7, 8],
            ..QdrantEngramConfig::default()
        };
        let adapter = Arc::new(QdrantEngramAdapter::new(
            qcfg,
            Arc::new(SimpleAsciiByteCodec),
        ));
        let fetched = adapter.poll_once().await.unwrap();
        assert_eq!(fetched, 2);
        server_task.await.unwrap();

        let top = adapter.top_hot_prefixes(2);
        assert_eq!(top[0].engram_id, "eng-core-persona");
        assert_eq!(top[0].access_frequency, 60);
        assert_eq!(top[0].tokens, vec![1, 2, 3, 4, 5, 6, 7, 8, 65, 66, 67, 68]);
        assert_eq!(top[1].engram_id, "eng-working-noise");
        assert_eq!(top[1].access_frequency, 40);

        assert!(adapter.poll_once().await.is_err());
        assert_eq!(adapter.top_hot_prefixes(2).len(), 2);

        let geom = KvSlabGeometry {
            num_pages: 16,
            tokens_per_page: 4,
            num_layers: 2,
            num_kv_heads: 2,
            head_dim: 32,
            dtype: DType::F16,
        };
        let radix = RadixCache::new(Arc::new(KvSlabAllocator::new_host_mock(geom)));
        let init_policy = EnginePolicy::default();
        let state = Arc::new(EngineState::new(init_policy.clone()));
        let warmer = Arc::new(EngramWarmManager::new(adapter, Arc::new(NoopKvPopulator)));
        let rsi = Arc::new(RsiPipeline::new(
            &init_policy,
            Arc::new(TraceRingBuffer::new(4)),
            Arc::new(MockReplayRunner),
            None,
            1,
        ));
        let wcfg = WardenConfig {
            engram_top_k: 2,
            max_pinned_slab_fraction: 0.50,
            ..Default::default()
        };
        let warden = IdleWarden::new(wcfg, state, radix.clone(), rsi, Arc::new(NoopVramMover))
            .with_prefix_warmer(warmer);

        let report = warden
            .run_preemptible_cycle(&CancellationToken::new())
            .await
            .unwrap();
        match report {
            CycleReport::Completed {
                engram_pages_warmed,
                ..
            } => assert_eq!(engram_pages_warmed, 4),
            CycleReport::Preempted => panic!("unexpected preemption"),
        }
        assert_eq!(
            radix
                .acquire_prefix(&[1, 2, 3, 4, 5, 6, 7, 8, 65, 66, 67, 68])
                .matched_token_len,
            12
        );
    }
}
