use arc_swap::ArcSwap;
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};
use tokio::sync::Notify;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SpeculativeConfig {
    pub enabled: bool,
    pub tree_depth: usize,
    pub branch_width: usize,
    pub draft_confidence_floor: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct KernelDispatchConfig {
    pub paged_attn_warps: u32,
    pub block_m: u32,
    pub block_n: u32,
    pub prefill_chunk_tokens: usize,
    pub custom_ptx_module_id: Option<u64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EnginePolicy {
    pub generation: u64,
    pub measured_tps: f64,
    pub spec: SpeculativeConfig,
    pub kernels: KernelDispatchConfig,
}

impl Default for EnginePolicy {
    fn default() -> Self {
        Self {
            generation: 0,
            measured_tps: 0.0,
            spec: SpeculativeConfig {
                enabled: true,
                tree_depth: 4,
                branch_width: 2,
                draft_confidence_floor: 0.45,
            },
            kernels: KernelDispatchConfig {
                paged_attn_warps: 4,
                block_m: 64,
                block_n: 64,
                prefill_chunk_tokens: 512,
                custom_ptx_module_id: None,
            },
        }
    }
}

/// Global lock-free engine state shared across Axum, Overlap Scheduler, and the 180s Warden.
pub struct EngineState {
    pub active_policy: ArcSwap<EnginePolicy>,
    pub in_flight_reqs: AtomicUsize,
    pub last_activity_epoch_ms: AtomicU64,
    pub boot_instant: Instant,
    pub wake_warden_preempt: Notify,
}

impl EngineState {
    pub fn new(initial_policy: EnginePolicy) -> Self {
        Self {
            active_policy: ArcSwap::from_pointee(initial_policy),
            in_flight_reqs: AtomicUsize::new(0),
            last_activity_epoch_ms: AtomicU64::new(0),
            boot_instant: Instant::now(),
            wake_warden_preempt: Notify::new(),
        }
    }

    #[inline]
    pub fn mark_request_start(&self) {
        self.in_flight_reqs.fetch_add(1, Ordering::AcqRel);
        self.touch_clock();
        self.wake_warden_preempt.notify_waiters();
    }

    #[inline]
    pub fn mark_request_end(&self) {
        self.in_flight_reqs.fetch_sub(1, Ordering::AcqRel);
        self.touch_clock();
    }

    #[inline]
    fn touch_clock(&self) {
        let elapsed_ms = self.boot_instant.elapsed().as_millis() as u64;
        self.last_activity_epoch_ms
            .store(elapsed_ms, Ordering::Release);
    }

    pub fn idle_duration(&self) -> Duration {
        if self.in_flight_reqs.load(Ordering::Acquire) > 0 {
            return Duration::ZERO;
        }
        let now_ms = self.boot_instant.elapsed().as_millis() as u64;
        let last_ms = self.last_activity_epoch_ms.load(Ordering::Acquire);
        Duration::from_millis(now_ms.saturating_sub(last_ms))
    }
}
