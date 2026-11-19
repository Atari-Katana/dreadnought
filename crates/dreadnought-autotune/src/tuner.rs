use crate::fingerprint::HardwareFingerprint;
use crate::space::{generate_tile_candidates, KernelTileConfig, TuningKey};
use crate::store::{AutotuneStoreError, ProfileStore, TunedProfileRecord};
use ahash::{AHashMap, AHashSet};
use arc_swap::ArcSwap;
use parking_lot::Mutex;
use std::sync::Arc;
use tokio_util::sync::CancellationToken;

/// Hardware benchmark callback implemented by `dreadnought-kernels` using CUDA event timers
/// (`cuEventElapsedTime`) over isolated scratch buffers.
pub trait KernelBenchRunner: Send + Sync {
    /// Executes `warmup_iters` untimed launches followed by `timed_iters` measured launches,
    /// returning `(median_latency_us, throughput_score)`. Returning `Err` skips invalid/unsupported tiles.
    fn benchmark_tile(
        &self,
        key: &TuningKey,
        candidate: &KernelTileConfig,
        warmup_iters: usize,
        timed_iters: usize,
        cancel: &CancellationToken,
    ) -> Result<(f64, f64), &'static str>;
}

#[derive(Clone, Copy, Debug)]
pub struct SweepConfig {
    pub warmup_iters: usize,
    pub timed_iters: usize,
    pub max_candidates_per_key: usize,
}

impl Default for SweepConfig {
    fn default() -> Self {
        Self {
            warmup_iters: 3,
            timed_iters: 10,
            max_candidates_per_key: 24,
        }
    }
}

pub struct AutotuneEngine<B: KernelBenchRunner> {
    hw: HardwareFingerprint,
    hw_sig: u64,
    sweep_cfg: SweepConfig,
    runner: Arc<B>,
    store: Option<Arc<ProfileStore>>,
    /// Wait-free hot-path dispatch map read on every kernel launch.
    live_cache: ArcSwap<AHashMap<TuningKey, KernelTileConfig>>,
    /// Unprofiled workload buckets encountered during live serving, drained by `dreadnought-warden`.
    pending_misses: Mutex<AHashSet<TuningKey>>,
}

impl<B: KernelBenchRunner> AutotuneEngine<B> {
    pub fn new(
        hw: HardwareFingerprint,
        sweep_cfg: SweepConfig,
        runner: Arc<B>,
        store: Option<Arc<ProfileStore>>,
    ) -> Result<Self, AutotuneStoreError> {
        let hw_sig = hw.signature_hash();
        let mut initial_map = AHashMap::new();
        if let Some(ref db) = store {
            for (k, rec) in db.load_all_for_hardware(hw_sig)? {
                initial_map.insert(k, rec.winner);
            }
        }
        Ok(Self {
            hw,
            hw_sig,
            sweep_cfg,
            runner,
            store,
            live_cache: ArcSwap::from_pointee(initial_map),
            pending_misses: Mutex::new(AHashSet::new()),
        })
    }

    #[inline]
    pub fn hardware(&self) -> &HardwareFingerprint {
        &self.hw
    }

    #[inline]
    pub fn hardware_signature(&self) -> u64 {
        self.hw_sig
    }

    pub fn cached_bucket_count(&self) -> usize {
        self.live_cache.load().len()
    }

    pub fn pending_miss_count(&self) -> usize {
        self.pending_misses.lock().len()
    }

    /// Wait-free hot-path lookup (~3 ns). On a cache miss, returns a hardware-safe heuristic
    /// immediately and enqueues `key` for offline sweeping during the next 180s idle window.
    #[inline]
    pub fn resolve_tile(&self, key: &TuningKey) -> KernelTileConfig {
        let guard = self.live_cache.load();
        if let Some(&cfg) = guard.get(key) {
            return cfg;
        }
        drop(guard);
        if let Some(mut misses) = self.pending_misses.try_lock() {
            misses.insert(key.clone());
        }
        KernelTileConfig::heuristic_default(&self.hw, key)
    }

    /// Sweeps all feasible tile candidates for `key`, persists the winner to `redb`,
    /// and atomically updates `live_cache`. Immediately aborts if `cancel` fires.
    pub fn sweep_key(
        &self,
        key: &TuningKey,
        cancel: &CancellationToken,
    ) -> Result<Option<TunedProfileRecord>, AutotuneStoreError> {
        if cancel.is_cancelled() {
            return Ok(None);
        }
        let candidates = generate_tile_candidates(&self.hw, key);
        let limit = candidates.len().min(self.sweep_cfg.max_candidates_per_key);
        let mut best_tile: Option<KernelTileConfig> = None;
        let mut best_latency_us = f64::INFINITY;
        let mut best_score = 0.0f64;
        let mut tested = 0usize;

        for cand in candidates.into_iter().take(limit) {
            if cancel.is_cancelled() {
                return Ok(None);
            }
            if let Ok((median_us, score)) = self.runner.benchmark_tile(
                key,
                &cand,
                self.sweep_cfg.warmup_iters,
                self.sweep_cfg.timed_iters,
                cancel,
            ) {
                tested += 1;
                if median_us < best_latency_us {
                    best_latency_us = median_us;
                    best_score = score;
                    best_tile = Some(cand);
                }
            }
        }

        let Some(winner) = best_tile else {
            return Ok(None);
        };
        let record = TunedProfileRecord {
            key: key.clone(),
            winner,
            median_latency_us: best_latency_us,
            throughput_score: best_score,
            candidates_tested: tested,
        };
        if let Some(ref db) = self.store {
            db.upsert_profile(&record)?;
        }
        // Wait-free RCU insertion into the live dispatch map
        self.live_cache.rcu(|current| {
            let mut next = (**current).clone();
            next.insert(key.clone(), winner);
            next
        });
        self.pending_misses.lock().remove(key);
        Ok(Some(record))
    }

    /// Invoked by `dreadnought-warden` Stage 3 during the 180s idle window to profile up to
    /// `max_buckets` newly observed `(batch_bucket, seq_len_bucket)` shapes.
    pub fn drain_and_tune_misses(
        &self,
        max_buckets: usize,
        cancel: &CancellationToken,
    ) -> Result<usize, AutotuneStoreError> {
        let targets: Vec<TuningKey> = {
            let misses = self.pending_misses.lock();
            misses.iter().take(max_buckets).cloned().collect()
        };
        let mut tuned_count = 0usize;
        for key in targets {
            if cancel.is_cancelled() {
                break;
            }
            if self.sweep_key(&key, cancel)?.is_some() {
                tuned_count += 1;
            }
        }
        Ok(tuned_count)
    }
}
