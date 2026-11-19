use parking_lot::RwLock;
use smallvec::SmallVec;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Captured live inference workload sample used for deterministic offline GPU replay.
#[derive(Clone, Debug)]
pub struct WorkloadTrace {
    pub trace_id: u64,
    pub prompt_tokens: Vec<u32>,
    pub target_decode_steps: usize,
    pub observed_alpha: f32,
    /// Golden baseline top-k `(token_idx, logit_val)` pairs at deterministic check positions
    /// captured from the unmutated generation-0 policy to anchor strict logit parity.
    pub golden_logit_anchors: SmallVec<[(u32, f32); 16]>,
}

/// Fixed-capacity ring buffer populated asynchronously off the hot path (`ObserverNode`).
pub struct TraceRingBuffer {
    slots: RwLock<Vec<Option<WorkloadTrace>>>,
    capacity: usize,
    write_cursor: AtomicUsize,
}

impl TraceRingBuffer {
    pub fn new(capacity: usize) -> Self {
        let cap = capacity.max(4);
        let mut vec = Vec::with_capacity(cap);
        vec.resize_with(cap, || None);
        Self {
            slots: RwLock::new(vec),
            capacity: cap,
            write_cursor: AtomicUsize::new(0),
        }
    }

    /// Records a workload trace in O(1) amortized slot overwrite order.
    pub fn record(&self, trace: WorkloadTrace) {
        let idx = self.write_cursor.fetch_add(1, Ordering::Relaxed) % self.capacity;
        let mut guard = self.slots.write();
        guard[idx] = Some(trace);
    }

    /// Snapshots up to `max_count` most-recent traces so `VerifierNode` can benchmark without holding locks.
    pub fn snapshot(&self, max_count: usize) -> Vec<WorkloadTrace> {
        let guard = self.slots.read();
        let cursor = self.write_cursor.load(Ordering::Relaxed);
        let mut out = Vec::with_capacity(max_count.min(self.capacity));
        for offset in 1..=self.capacity {
            if out.len() >= max_count {
                break;
            }
            let idx = (cursor + self.capacity - (offset % self.capacity)) % self.capacity;
            if let Some(ref trace) = guard[idx] {
                out.push(trace.clone());
            }
        }
        out
    }

    pub fn len(&self) -> usize {
        self.slots.read().iter().flatten().count()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}
