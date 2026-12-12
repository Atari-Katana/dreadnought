//! Bounded FIFO admission, `/v1/decide` priority, aged least-remaining prefill fairness,
//! 30-second service-turn pressure control, and preemption victim selection (`engine/scheduler.h`).

use std::collections::VecDeque;

use crate::error::{RuntimeError, RuntimeResult};
use crate::types::MAX_CONCURRENCY;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RequestSlotState {
    Prefilling,
    Replaying,
    DecodeReady,
    ControlReady,
    Finished,
    Paused,
}

#[derive(Debug, Clone)]
pub struct ScheduledRequest {
    pub id: u64,
    pub is_decision: bool,
    pub admission_bypasses: u32,
    pub state: RequestSlotState,
    pub prefill_remaining_tokens: u32,
    pub pause_replay_tokens: u32,
    pub materializing: bool,
    pub recovery_pending: bool,
    pub licensed_remaining: u32,
}

impl ScheduledRequest {
    pub fn is_prefilling(&self) -> bool {
        self.state == RequestSlotState::Prefilling
    }

    pub fn is_replaying(&self) -> bool {
        self.state == RequestSlotState::Replaying
    }

    pub fn is_decode_ready(&self) -> bool {
        self.state == RequestSlotState::DecodeReady
    }

    pub fn is_control_ready(&self) -> bool {
        self.state == RequestSlotState::ControlReady
    }

    pub fn is_model_finished(&self) -> bool {
        self.state == RequestSlotState::Finished
    }
}

/// Fairness and round-membership controller over `1..=8` resident lanes.
#[derive(Debug)]
pub struct Scheduler {
    prefill_cursor: u32,
    prefill_waiter: [u64; MAX_CONCURRENCY as usize],
    prefill_waited: [u64; MAX_CONCURRENCY as usize],
    scan_after: u64,
    admission_scan_head: u64,
    admission_scan_remaining: Vec<u64>,
    admission_scan_requested: bool,
    service_order: VecDeque<u64>,
    pressure: bool,
    contended: bool,
    served: bool,
    service_ns: u64,
    recovery_ns: u64,
    quantum_ns: u64,
}

impl Default for Scheduler {
    fn default() -> Self {
        Self::new(
            infernix_core::tuning::active_tuning()
                .runtime
                .service_quantum_ns,
        )
    }
}

impl Scheduler {
    pub fn new(quantum_ns: u64) -> Self {
        Self {
            prefill_cursor: 0,
            prefill_waiter: [0; MAX_CONCURRENCY as usize],
            prefill_waited: [0; MAX_CONCURRENCY as usize],
            scan_after: 0,
            admission_scan_head: 0,
            admission_scan_remaining: Vec::new(),
            admission_scan_requested: false,
            service_order: VecDeque::new(),
            pressure: false,
            contended: false,
            served: false,
            service_ns: 0,
            recovery_ns: 0,
            quantum_ns: quantum_ns.max(1),
        }
    }

    /// Decisions insert ahead of non-decisions in arrival order; others append.
    pub fn enqueue(fresh: &mut VecDeque<ScheduledRequest>, req: ScheduledRequest) {
        if !req.is_decision {
            fresh.push_back(req);
            return;
        }
        let mut at = fresh.len();
        while at > 0 && !fresh[at - 1].is_decision {
            at -= 1;
        }
        fresh.insert(at, req);
    }

    /// True if admitting `req` would bypass an older waiting request whose allowance is spent.
    pub fn passes_spent(fresh: &VecDeque<ScheduledRequest>, req_id: u64, concurrency: u32) -> bool {
        fresh
            .iter()
            .any(|w| w.id < req_id && w.admission_bypasses >= concurrency)
    }

    /// Decisions try reserved lanes `[general..concurrency)` first, then `[0..general)`.
    pub fn free_lane<F>(
        concurrency: u32,
        decision_lanes: u32,
        is_decision: bool,
        mut is_free: F,
    ) -> Option<u32>
    where
        F: FnMut(u32) -> bool,
    {
        let general = concurrency.saturating_sub(decision_lanes.min(concurrency));
        if is_decision {
            for lane in general..concurrency {
                if is_free(lane) {
                    return Some(lane);
                }
            }
        }
        (0..general).find(|&lane| is_free(lane))
    }

    fn prefill_key(&self, req: &ScheduledRequest, lane: usize) -> i64 {
        let rem = if req.is_replaying() {
            0i64
        } else {
            i64::from(req.prefill_remaining_tokens)
        };
        let waited = if self.prefill_waiter[lane] == req.id {
            self.prefill_waited[lane]
        } else {
            0
        };
        let div = infernix_core::tuning::active_tuning()
            .runtime
            .prefill_aging_divisor
            .max(1);
        rem - ((waited / div) as i64)
    }

    pub fn next_prefill(
        &self,
        slots: &[Option<ScheduledRequest>],
        concurrency: u32,
    ) -> Option<u32> {
        let c = concurrency.min(slots.len() as u32) as usize;
        let mut decision_lane: Option<(u32, u64)> = None;
        let mut overdue = false;
        for (lane, slot) in slots[..c].iter().enumerate() {
            let Some(req) = slot else {
                continue;
            };
            if !(req.is_prefilling() || req.is_replaying()) {
                continue;
            }
            if !req.is_decision {
                overdue = overdue || self.prefill_key(req, lane) < 0;
            } else if decision_lane.is_none_or(|(_, id)| req.id < id) {
                decision_lane = Some((lane as u32, req.id));
            }
        }
        if let Some((lane, _)) = decision_lane
            && !overdue
        {
            return Some(lane);
        }

        let mut best: Option<(u32, i64)> = None;
        for offset in 0..c {
            let lane = ((self.prefill_cursor as usize) + offset) % c;
            let Some(req) = &slots[lane] else {
                continue;
            };
            if !(req.is_prefilling() || req.is_replaying()) {
                continue;
            }
            let key = self.prefill_key(req, lane);
            if best.is_none_or(|(_, bk)| key < bk) {
                best = Some((lane as u32, key));
            }
        }
        best.map(|(l, _)| l)
    }

    pub fn prefill_turn(
        &self,
        runnable: &[Option<ScheduledRequest>],
        concurrency: u32,
        priority: Option<u32>,
    ) -> Option<u32> {
        if let Some(p) = priority
            && (p as usize) < runnable.len()
            && p < concurrency
            && let Some(req) = &runnable[p as usize]
            && (req.is_prefilling() || req.is_replaying())
        {
            return Some(p);
        }
        self.next_prefill(runnable, concurrency)
    }

    pub fn prefill_executed(
        &mut self,
        lane: u32,
        concurrency: u32,
        slots: &[Option<ScheduledRequest>],
        tokens: u32,
        decision: bool,
    ) {
        let c = concurrency.min(slots.len() as u32);
        if !decision && c > 0 {
            self.prefill_cursor = (lane + 1) % c;
        }
        for (other, slot) in slots[..c as usize].iter().enumerate() {
            let Some(req) = slot else {
                continue;
            };
            if other == lane as usize || !(req.is_prefilling() || req.is_replaying()) {
                continue;
            }
            if self.prefill_waiter[other] != req.id {
                self.prefill_waiter[other] = req.id;
                self.prefill_waited[other] = 0;
            }
            self.prefill_waited[other] =
                self.prefill_waited[other].saturating_add(u64::from(tokens));
        }
    }

    pub fn begin_admission_scan(&mut self) {
        self.admission_scan_requested = true;
    }

    pub fn admission_scan_pending(&self) -> bool {
        self.admission_scan_requested || !self.admission_scan_remaining.is_empty()
    }

    pub fn admission_candidate_checked(&mut self, request_id: u64) {
        self.admission_scan_remaining.retain(|&id| id != request_id);
        if request_id != self.admission_scan_head {
            self.scan_after = request_id;
        }
    }

    pub fn fresh_candidates(
        &mut self,
        fresh: &VecDeque<ScheduledRequest>,
        concurrency: u32,
    ) -> Vec<u64> {
        if fresh.is_empty() {
            self.admission_scan_requested = false;
            self.admission_scan_remaining.clear();
            return Vec::new();
        }
        self.admission_scan_head = fresh[0].id;
        let spent = fresh
            .iter()
            .filter(|r| r.admission_bypasses >= concurrency)
            .map(|r| r.id)
            .min();
        let eligible = |r: &ScheduledRequest| spent.is_none_or(|s| r.id <= s) || r.is_decision;
        if self.admission_scan_requested {
            self.admission_scan_remaining.clear();
            for r in fresh {
                if eligible(r) {
                    self.admission_scan_remaining.push(r.id);
                }
            }
            self.admission_scan_requested = false;
        } else {
            self.admission_scan_remaining
                .retain(|&id| fresh.iter().any(|r| r.id == id && eligible(r)));
        }
        if self.admission_scan_remaining.is_empty() {
            return Vec::new();
        }
        let rem = |id: u64| self.admission_scan_remaining.contains(&id);
        let mut out = vec![fresh[0].id];
        if let Some(sp) = spent
            && sp != fresh[0].id
            && rem(sp)
        {
            out.push(sp);
        }
        let mut decisions = Vec::new();
        let mut younger = Vec::new();
        for r in fresh.iter().skip(1) {
            if Some(r.id) == spent || !eligible(r) || !rem(r.id) {
                continue;
            }
            if r.is_decision {
                decisions.push(r.id);
            } else {
                younger.push(r.id);
            }
        }
        younger.sort_unstable();
        if let Some(pos) = younger.iter().position(|&id| id > self.scan_after) {
            younger.rotate_left(pos);
        }
        decisions.extend(younger);
        decisions.truncate(concurrency as usize);
        out.extend(decisions);
        out
    }

    pub fn admitted(
        &mut self,
        fresh: &mut VecDeque<ScheduledRequest>,
        admitted_id: u64,
        concurrency: u32,
        charges: bool,
    ) -> RuntimeResult<ScheduledRequest> {
        let pos = fresh
            .iter()
            .position(|r| r.id == admitted_id)
            .ok_or_else(|| RuntimeError::InvalidOptions("admitted id missing from queue".into()))?;
        if charges && Self::passes_spent(fresh, admitted_id, concurrency) {
            return Err(RuntimeError::InvalidOptions(
                "fresh admission exceeded FIFO bypass allowance".into(),
            ));
        }
        let req = fresh.remove(pos).unwrap();
        if charges {
            for waiting in fresh.iter_mut() {
                if waiting.id < req.id {
                    waiting.admission_bypasses = waiting.admission_bypasses.saturating_add(1);
                }
            }
        }
        self.service_order.push_back(req.id);
        Ok(req)
    }

    pub fn progress_owner(&self) -> Option<u64> {
        self.pressure
            .then(|| self.service_order.front().copied())
            .flatten()
    }

    pub fn require_progress(&mut self, request_id: u64) -> RuntimeResult<()> {
        self.contended = true;
        if self.pressure {
            return Ok(());
        }
        let owner_pos = self
            .service_order
            .iter()
            .position(|&id| id == request_id)
            .ok_or_else(|| {
                RuntimeError::InvalidOptions("waiter absent from admitted set".into())
            })?;
        self.service_order.rotate_left(owner_pos);
        self.pressure = true;
        self.reset_service();
        Ok(())
    }

    pub fn served(&mut self, request_id: u64, elapsed_ns: u64) {
        if self.progress_owner() != Some(request_id) {
            return;
        }
        self.served = true;
        let headroom = self.quantum_ns.saturating_sub(self.service_ns);
        self.service_ns += elapsed_ns.min(headroom);
    }

    pub fn recovery_work(&mut self, request_id: u64, elapsed_ns: u64) {
        if self.progress_owner() == Some(request_id) {
            let headroom = self.quantum_ns.saturating_sub(self.recovery_ns);
            self.recovery_ns += elapsed_ns.min(headroom);
        }
    }

    pub fn advance_service(&mut self, have_paused: bool, recovering: bool) -> bool {
        if !self.pressure || recovering || !self.served {
            return false;
        }
        let target = self.quantum_ns.max(self.recovery_ns);
        if self.service_ns < target && self.service_order.len() > 1 {
            return false;
        }
        if !have_paused && (!self.contended || self.service_order.len() <= 1) {
            self.pressure = false;
            self.begin_admission_scan();
        } else if !self.service_order.is_empty() {
            self.service_order.rotate_left(1);
        }
        self.reset_service();
        self.contended = false;
        true
    }

    pub fn finished(&mut self, request_id: u64) {
        let was_owner = self.progress_owner() == Some(request_id);
        self.service_order.retain(|&id| id != request_id);
        if was_owner {
            self.reset_service();
        }
        if self.service_order.is_empty() {
            self.pressure = false;
        }
        self.begin_admission_scan();
    }

    pub fn preemption_victim(
        &self,
        slots: &[Option<ScheduledRequest>],
        concurrency: u32,
        excluded: &[u32],
    ) -> Option<u32> {
        let owner = self.progress_owner()?;
        let c = concurrency.min(slots.len() as u32) as usize;
        let mut chosen: Option<(u32, u32, u64)> = None;
        let mut chosen_dec: Option<(u32, u32, u64)> = None;
        for (lane, slot) in slots[..c].iter().enumerate() {
            let l32 = lane as u32;
            let Some(req) = slot else {
                continue;
            };
            if req.id == owner
                || req.materializing
                || req.is_model_finished()
                || req.recovery_pending
                || excluded.contains(&l32)
            {
                continue;
            }
            let cost = req.pause_replay_tokens;
            let cand = (l32, cost, req.id);
            let target = if req.is_decision {
                &mut chosen_dec
            } else {
                &mut chosen
            };
            if target.is_none_or(|(_, bc, bid)| cost < bc || (cost == bc && req.id > bid)) {
                *target = Some(cand);
            }
        }
        chosen.or(chosen_dec).map(|(l, _, _)| l)
    }

    fn reset_service(&mut self) {
        self.served = false;
        self.service_ns = 0;
        self.recovery_ns = 0;
    }
}
