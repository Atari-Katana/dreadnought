//! Epoch-fenced expert FramePool and PCIe/CPU multiplicity miss cost controller
//! (`expert_offload/expert_cache.cpp`, `mult_miss_controller.cpp`).

use std::collections::VecDeque;

pub const K_MULT_LINK_X16: f64 = 47.9e9;
pub const K_MULT_LINK_X8: f64 = 27.6e9;
pub const K_MULT_LINK_FACTOR_X8: f64 = 2.0;
pub const K_MULT_LINK_FACTOR_MAX: f64 = 6.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FrameState {
    Free,
    Held,
    Pending,
    Unbacked,
    Loaned,
    Demoting,
}

/// Epoch-fenced GPU expert frame pool supporting dynamic resize, temporary lending, and demotion holds.
pub struct FramePool {
    rounds_in_flight: u32,
    backed: u32,
    loaned: u32,
    free: Vec<u32>,
    pending: VecDeque<(u64, u32)>,
    state: Vec<FrameState>,
}

impl FramePool {
    pub fn new(frames: u32, rounds_in_flight: u32, max_frames: u32) -> Self {
        let total = max_frames.max(frames);
        let mut state = vec![FrameState::Unbacked; total as usize];
        let mut free = Vec::with_capacity(frames as usize);
        for f in (0..frames).rev() {
            state[f as usize] = FrameState::Free;
            free.push(f);
        }
        Self {
            rounds_in_flight,
            backed: frames,
            loaned: 0,
            free,
            pending: VecDeque::new(),
            state,
        }
    }

    pub fn acquire(&mut self) -> Option<u32> {
        while let Some(f) = self.free.pop() {
            if self.state[f as usize] == FrameState::Free {
                self.state[f as usize] = FrameState::Held;
                return Some(f);
            }
        }
        None
    }

    pub fn release_now(&mut self, frame: u32) {
        self.state[frame as usize] = FrameState::Free;
        self.free.push(frame);
    }

    pub fn retire(&mut self, frame: u32, round_started: u64) {
        self.state[frame as usize] = FrameState::Pending;
        self.pending
            .push_back((round_started + u64::from(self.rounds_in_flight), frame));
    }

    pub fn on_round_done(&mut self, round_done: u64) {
        while let Some(&(ready_at, f)) = self.pending.front() {
            if ready_at > round_done {
                break;
            }
            self.pending.pop_front();
            if self.state[f as usize] == FrameState::Pending {
                self.state[f as usize] = FrameState::Free;
                self.free.push(f);
            }
        }
    }

    pub fn on_quiescent(&mut self) {
        while let Some((_, f)) = self.pending.pop_front() {
            if self.state[f as usize] == FrameState::Pending {
                self.state[f as usize] = FrameState::Free;
                self.free.push(f);
            }
        }
    }

    pub fn hold(&mut self, frame: u32) {
        self.state[frame as usize] = FrameState::Demoting;
    }

    pub fn release_held(&mut self, frame: u32) {
        if self.state[frame as usize] == FrameState::Demoting {
            self.state[frame as usize] = FrameState::Free;
            self.free.push(frame);
        }
    }

    pub fn lend(&mut self, first: u32, count: u32) {
        for f in first..first.saturating_add(count).min(self.backed) {
            if self.state[f as usize] == FrameState::Free {
                self.state[f as usize] = FrameState::Loaned;
                self.loaned += 1;
            }
        }
    }

    pub fn give_back(&mut self, first: u32, count: u32) {
        for f in first..first.saturating_add(count).min(self.backed) {
            if self.state[f as usize] == FrameState::Loaned {
                self.state[f as usize] = FrameState::Free;
                self.loaned = self.loaned.saturating_sub(1);
                self.free.push(f);
            }
        }
    }

    pub fn free_count(&self) -> usize {
        self.free
            .iter()
            .filter(|&&f| self.state[f as usize] == FrameState::Free)
            .count()
    }

    pub fn loaned_count(&self) -> u32 {
        self.loaned
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MissCostParams {
    pub pcie_expert_us: f32,
    pub gpu_mma_per_col_us: f32,
    pub cpu_base_us: f32,
    pub cpu_per_col_us: f32,
    pub max_cpu_jobs: u16,
    pub max_cpu_job_columns: u16,
}

pub fn mult_link_factor(link_bytes_per_second: f64) -> f64 {
    if !link_bytes_per_second.is_finite() || link_bytes_per_second <= 0.0 {
        return K_MULT_LINK_FACTOR_X8;
    }
    if link_bytes_per_second >= K_MULT_LINK_X16 {
        return 1.0;
    }
    let t =
        (K_MULT_LINK_X16 / link_bytes_per_second).ln() / (K_MULT_LINK_X16 / K_MULT_LINK_X8).ln();
    (1.0 + (K_MULT_LINK_FACTOR_X8 - 1.0) * t).clamp(1.0, K_MULT_LINK_FACTOR_MAX)
}

pub fn calibrate_mult_cost_params(
    record_bytes: u64,
    link_bytes_per_second: f64,
    link_factor: f64,
    cpu_expert_rate: f64,
    cpu_column_rate: f64,
    max_cpu_jobs: u16,
    max_cpu_job_columns: u16,
) -> MissCostParams {
    let rt = &infernix_core::tuning::active_tuning().runtime;
    let pcie =
        if record_bytes > 0 && link_bytes_per_second > 0.0 && link_bytes_per_second.is_finite() {
            (1.0e6 * (record_bytes as f64) / link_bytes_per_second * link_factor)
                .clamp(1.0, 20_000.0) as f32
        } else {
            rt.expert_pcie_fallback_us as f32
        };
    let (cpu_base, cpu_per_col) = if cpu_expert_rate > 0.0 && cpu_expert_rate.is_finite() {
        let t1 = 1.0e6 / cpu_expert_rate;
        if cpu_column_rate > 0.0 && cpu_column_rate.is_finite() {
            let t8 = 8.0e6 / cpu_column_rate;
            let per = ((t8 - t1) / 7.0).clamp(0.5, 5000.0);
            let base = (t1 - per).clamp(1.0, 5000.0);
            (base as f32, per as f32)
        } else {
            (
                (t1 * 0.72).clamp(1.0, 5000.0) as f32,
                (t1 * 0.28).clamp(0.5, 5000.0) as f32,
            )
        }
    } else {
        (
            rt.expert_cpu_base_us as f32,
            rt.expert_cpu_per_col_us as f32,
        )
    };
    MissCostParams {
        pcie_expert_us: pcie,
        gpu_mma_per_col_us: rt.expert_gpu_mma_per_col_us as f32,
        cpu_base_us: cpu_base,
        cpu_per_col_us: cpu_per_col,
        max_cpu_jobs,
        max_cpu_job_columns,
    }
}

pub struct LayerSkewController {
    base: MissCostParams,
    live: MissCostParams,
    scale: f32,
    reproducible: bool,
}

impl LayerSkewController {
    pub fn new(initial: MissCostParams, reproducible: bool) -> Self {
        Self {
            base: initial,
            live: initial,
            scale: 1.0,
            reproducible,
        }
    }

    pub fn update_from_cpu_speed_ratio(&mut self, speed_ratio: f64) -> MissCostParams {
        if self.reproducible || !speed_ratio.is_finite() || speed_ratio <= 0.0 {
            return self.live;
        }
        let rt = &infernix_core::tuning::active_tuning().runtime;
        let (lo, hi) = (
            rt.expert_skew_clamp_min as f32,
            rt.expert_skew_clamp_max as f32,
        );
        let alpha = rt.expert_skew_ewma_alpha as f32;
        let target = (speed_ratio as f32).clamp(lo, hi);
        self.scale = ((1.0 - alpha) * self.scale + alpha * target).clamp(lo, hi);
        self.live.pcie_expert_us = self.base.pcie_expert_us * self.scale;
        self.live
    }

    pub fn live(&self) -> MissCostParams {
        self.live
    }
}
