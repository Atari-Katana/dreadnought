//! Offloaded MoE residency encoding and Zhang binary64 LFRU replacement policy
//! (`expert_offload/expert_cache.cpp`).

use crate::error::{RuntimeError, RuntimeResult};

pub const K_MAX_FRAME: u32 = (1 << 24) - 1;
pub const K_NONE: u32 = u32::MAX;
pub const K_COUNT_FLOOR: f64 = 1.0 / 1024.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum ResidencyState {
    Absent = 0,
    Loading = 1,
    Ready = 2,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResidencyEntry {
    pub state: ResidencyState,
    pub generation: u32,
    pub frame: u32,
}

impl ResidencyEntry {
    pub fn encode(self) -> RuntimeResult<u32> {
        if self.frame > K_MAX_FRAME || self.generation > 63 {
            return Err(RuntimeError::InvalidOptions(
                "residency entry out of range".into(),
            ));
        }
        Ok(((self.state as u32) << 30) | (self.generation << 24) | self.frame)
    }

    pub fn decode(word: u32) -> RuntimeResult<Self> {
        let st = match word >> 30 {
            0 => ResidencyState::Absent,
            1 => ResidencyState::Loading,
            2 => ResidencyState::Ready,
            other => {
                return Err(RuntimeError::InvalidOptions(format!(
                    "invalid residency state {other}"
                )));
            }
        };
        Ok(Self {
            state: st,
            generation: (word >> 24) & 63,
            frame: word & K_MAX_FRAME,
        })
    }

    pub const fn next(self, state: ResidencyState, frame: u32) -> Self {
        Self {
            state,
            generation: (self.generation + 1) & 63,
            frame: if matches!(state, ResidencyState::Absent) {
                0
            } else {
                frame
            },
        }
    }
}

#[derive(Debug, Default, Clone)]
pub struct LfruStep {
    pub hits: Vec<u32>,
    pub misses: Vec<u32>,
    pub admitted: Vec<u32>,
    pub victims: Vec<u32>,
}

/// Binary64 LFRU policy: `score = f / (now - last + 1)` with periodic exponential halving.
pub struct LfruPolicy {
    capacity: u32,
    halving_period: u32,
    now: u64,
    count: Vec<f64>,
    last: Vec<u64>,
    slot: Vec<u32>,
    residents: Vec<u32>,
}

impl LfruPolicy {
    pub fn new(num_keys: u32, capacity: u32, halving_period: u32) -> Self {
        Self {
            capacity,
            halving_period,
            now: 0,
            count: vec![0.0; num_keys as usize],
            last: vec![0; num_keys as usize],
            slot: vec![K_NONE; num_keys as usize],
            residents: Vec::with_capacity(capacity as usize),
        }
    }

    pub fn resident(&self, key: u32) -> bool {
        self.slot.get(key as usize).copied().unwrap_or(K_NONE) != K_NONE
    }

    pub fn score(&self, key: u32) -> f64 {
        let k = key as usize;
        self.count[k] / ((self.now - self.last[k] + 1) as f64)
    }

    pub fn residents(&self) -> &[u32] {
        &self.residents
    }

    pub fn capacity(&self) -> u32 {
        self.capacity
    }

    pub fn now(&self) -> u64 {
        self.now
    }

    pub fn count(&self, key: u32) -> f64 {
        self.count[key as usize]
    }

    fn insert(&mut self, key: u32) {
        let idx = self.residents.len() as u32;
        self.slot[key as usize] = idx;
        self.residents.push(key);
    }

    fn erase(&mut self, key: u32) {
        let at = self.slot[key as usize] as usize;
        let tail = *self.residents.last().unwrap();
        self.residents[at] = tail;
        self.slot[tail as usize] = at as u32;
        self.residents.pop();
        self.slot[key as usize] = K_NONE;
    }

    pub fn admit_free(&mut self, key: u32) -> bool {
        if self.resident(key) || self.residents.len() >= self.capacity as usize {
            return false;
        }
        self.insert(key);
        true
    }

    pub fn exchange(&mut self, in_key: u32, out_key: u32) {
        self.erase(out_key);
        self.insert(in_key);
    }

    pub fn evict(&mut self, key: u32) {
        if self.resident(key) {
            self.erase(key);
        }
    }

    pub fn credit(&mut self, keys: &[u32], amounts: &[f64]) {
        for (&k, &amt) in keys.iter().zip(amounts.iter()) {
            let i = k as usize;
            self.count[i] += amt;
            self.last[i] = self.now;
        }
    }

    pub fn seed(&mut self, resident_keys: &[u32], counts: &[u32]) {
        for (i, &c) in counts.iter().enumerate().take(self.count.len()) {
            self.count[i] = f64::from(c);
        }
        for &k in resident_keys {
            if !self.resident(k) && self.residents.len() < self.capacity as usize {
                self.insert(k);
            }
        }
    }

    pub fn rank_seeds(&mut self, ranked: &[u32]) {
        let n = ranked.len();
        for (i, &k) in ranked.iter().enumerate() {
            if (k as usize) < self.count.len() {
                self.count[k as usize] += 0.5 * ((n - i) as f64) / ((n + 1) as f64);
            }
        }
    }

    fn lowest_victim(&self, protect: &[u32]) -> Option<u32> {
        let mut best: Option<(f64, u32)> = None;
        for &k in &self.residents {
            if protect.contains(&k) {
                continue;
            }
            let sc = self.score(k);
            if best.is_none_or(|(bs, bk)| sc < bs || (sc == bs && k < bk)) {
                best = Some((sc, k));
            }
        }
        best.map(|(_, k)| k)
    }

    pub fn step(&mut self, group: &[u32], admission_budget: usize, out: &mut LfruStep) {
        out.hits.clear();
        out.misses.clear();
        out.admitted.clear();
        out.victims.clear();

        self.now += 1;
        let rt = &infernix_core::tuning::active_tuning().runtime;
        if self.halving_period != 0 && self.now.is_multiple_of(u64::from(self.halving_period)) {
            for c in &mut self.count {
                let h = *c * rt.expert_lfru_decay;
                *c = if h < rt.expert_lfru_count_floor {
                    0.0
                } else {
                    h
                };
            }
        }

        for &k in group {
            self.count[k as usize] += 1.0;
            self.last[k as usize] = self.now;
            if self.resident(k) {
                out.hits.push(k);
            } else {
                out.misses.push(k);
            }
        }
        if out.misses.is_empty() || self.capacity == 0 {
            return;
        }

        let mut ranked = out.misses.clone();
        ranked.sort_by(|&a, &b| {
            self.score(b)
                .partial_cmp(&self.score(a))
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.cmp(&b))
        });

        let mut budget = admission_budget;
        for miss in ranked {
            if budget == 0 {
                break;
            }
            if self.residents.len() < self.capacity as usize {
                self.insert(miss);
                out.admitted.push(miss);
                budget -= 1;
                continue;
            }
            if let Some(vic) = self.lowest_victim(group)
                && self.score(miss) > self.score(vic)
            {
                self.erase(vic);
                self.insert(miss);
                out.victims.push(vic);
                out.admitted.push(miss);
                budget -= 1;
            }
        }
    }

    pub fn promote(&mut self, key: u32, protect: &[u32]) -> Option<u32> {
        if self.resident(key) || self.capacity == 0 {
            return None;
        }
        if self.residents.len() < self.capacity as usize {
            self.insert(key);
            return None;
        }
        let vic = self.lowest_victim(protect)?;
        self.erase(vic);
        self.insert(key);
        Some(vic)
    }

    pub fn set_capacity(&mut self, new_capacity: u32, victims: &mut Vec<u32>) {
        self.capacity = new_capacity;
        while self.residents.len() > new_capacity as usize {
            let Some(v) = self.lowest_victim(&[]) else {
                break;
            };
            self.erase(v);
            victims.push(v);
        }
    }
}
