//! Byte-budgeted host prefix-cache store synchronizing `PrefixCacheIndex` metadata
//! with retained `HostStateSnapshot` payloads so evicted snapshots are always reaped.

use std::collections::HashMap;

use infernix_core::host_system::host_memory_snapshot;
use infernix_core::kv_format::PAGED_KV_PAGE_SIZE;

use crate::error::RuntimeError;
use crate::model_program::HostStateSnapshot;
use crate::prefix_index::{PrefixCacheIndex, SnapshotKind, SnapshotRef};
use crate::types::FinishReason;

/// Computes a safe host prefix-cache RAM budget from the configured limit and live host RAM.
pub fn compute_host_cache_budget(configured_bytes: u64, ram_free_floor_bytes: u64) -> u64 {
    if configured_bytes == 0 {
        return 0;
    }
    if let Ok(mem) = host_memory_snapshot()
        && mem.total_physical > 0
    {
        let above_floor = mem.available_physical.saturating_sub(ram_free_floor_bytes);
        let safe_cap = (above_floor / 2).min(mem.total_physical / 8);
        return configured_bytes.min(safe_cap);
    }
    configured_bytes.min(2u64 << 30)
}

/// Bounded host-memory store pairing `PrefixCacheIndex` with `HostStateSnapshot` payloads.
pub struct HostPrefixCacheStore {
    index: PrefixCacheIndex,
    snapshots: HashMap<SnapshotRef, HostStateSnapshot>,
    used_bytes: u64,
    max_bytes: u64,
    ram_free_floor_bytes: u64,
    enforce_live_ram_floor: bool,
}

impl HostPrefixCacheStore {
    /// Creates a store whose byte budget is bounded by `compute_host_cache_budget`.
    pub fn new(
        index: PrefixCacheIndex,
        configured_bytes: u64,
        ram_free_floor_bytes: u64,
    ) -> Self {
        Self {
            index,
            snapshots: HashMap::new(),
            used_bytes: 0,
            max_bytes: compute_host_cache_budget(configured_bytes, ram_free_floor_bytes),
            ram_free_floor_bytes,
            enforce_live_ram_floor: true,
        }
    }

    /// Creates a store with an explicit byte budget and no live `/proc/meminfo` floor check.
    pub fn with_budget(
        index: PrefixCacheIndex,
        max_bytes: u64,
        ram_free_floor_bytes: u64,
    ) -> Self {
        Self {
            index,
            snapshots: HashMap::new(),
            used_bytes: 0,
            max_bytes,
            ram_free_floor_bytes,
            enforce_live_ram_floor: false,
        }
    }

    pub fn used_bytes(&self) -> u64 {
        self.used_bytes
    }

    pub fn max_bytes(&self) -> u64 {
        self.max_bytes
    }

    pub fn snapshot_count(&self) -> usize {
        self.index.snapshot_count()
    }

    pub fn stored_snapshot_count(&self) -> usize {
        self.snapshots.len()
    }

    pub fn index_mut(&mut self) -> &mut PrefixCacheIndex {
        &mut self.index
    }

    pub fn index_and_snapshots_mut(
        &mut self,
    ) -> (&mut PrefixCacheIndex, &HashMap<SnapshotRef, HostStateSnapshot>) {
        (&mut self.index, &self.snapshots)
    }

    pub fn pin_path(&mut self, snap: SnapshotRef) -> bool {
        self.index.pin_path(snap)
    }

    pub fn unpin_path(&mut self, snap: SnapshotRef) -> bool {
        self.index.unpin_path(snap)
    }

    /// Releases all retained host snapshots and resets tracked byte usage.
    pub fn clear(&mut self) {
        self.snapshots.clear();
        self.used_bytes = 0;
        let _ = self.index.drain_evicted();
    }

    /// Reaps any snapshots evicted from `PrefixCacheIndex`, freeing their host buffers.
    pub fn reap_evicted(&mut self) -> u64 {
        let mut freed = 0u64;
        for evicted in self.index.drain_evicted() {
            if let Some(old) = self.snapshots.remove(&evicted) {
                let bytes = old.host_bytes();
                self.used_bytes = self.used_bytes.saturating_sub(bytes);
                freed = freed.saturating_add(bytes);
            }
        }
        freed
    }

    /// Admits an endpoint snapshot if within budget and live RAM floor, evicting unpinned
    /// entries as needed and reaping all evicted payloads immediately.
    pub fn publish_endpoint(
        &mut self,
        tokens: &[i32],
        snap: HostStateSnapshot,
        finish_reason: FinishReason,
        has_grammar: bool,
        now_ms: u64,
    ) -> Option<SnapshotRef> {
        let snap_bytes = snap.host_bytes();
        if self.max_bytes == 0 || snap_bytes > self.max_bytes {
            return None;
        }

        if self.enforce_live_ram_floor
            && self.ram_free_floor_bytes > 0
            && let Ok(mem) = host_memory_snapshot()
            && mem.available_physical < self.ram_free_floor_bytes
        {
            let mut freed = 0u64;
            while mem.available_physical.saturating_add(freed) < self.ram_free_floor_bytes
                && self.index.evict_one_host_snapshot_forced()
            {
                freed = freed.saturating_add(self.reap_evicted());
            }
            if mem.available_physical.saturating_add(freed) < self.ram_free_floor_bytes {
                return None;
            }
        }

        while self.used_bytes.saturating_add(snap_bytes) > self.max_bytes
            && self.index.evict_one_host_snapshot(now_ms)
        {
            self.reap_evicted();
        }
        while self.used_bytes.saturating_add(snap_bytes) > self.max_bytes
            && self.index.evict_one_host_snapshot_forced()
        {
            self.reap_evicted();
        }
        if self.used_bytes.saturating_add(snap_bytes) > self.max_bytes {
            return None;
        }

        let slab_cost = (tokens.len().div_ceil(PAGED_KV_PAGE_SIZE as usize)).max(1) as u32;
        let mut pub_res =
            self.index
                .publish_snapshot(tokens, &[], SnapshotKind::Endpoint, slab_cost);
        self.reap_evicted();
        if matches!(pub_res, Err(RuntimeError::CapacityRefused(_)))
            && self.index.evict_one_host_snapshot_forced()
        {
            self.reap_evicted();
            pub_res =
                self.index
                    .publish_snapshot(tokens, &[], SnapshotKind::Endpoint, slab_cost);
            self.reap_evicted();
        }
        let Ok(sref) = pub_res else {
            return None;
        };

        match finish_reason {
            FinishReason::ToolCalls => {
                self.index.hold_for_tool_call(sref, now_ms);
            }
            FinishReason::Stop => {
                if has_grammar {
                    self.index.hold_for_tool_call(sref, now_ms);
                } else {
                    self.index.hold_for_next_turn(sref, now_ms);
                }
            }
            _ => {}
        }

        if let Some(prev) = self.snapshots.insert(sref, snap) {
            self.used_bytes = self.used_bytes.saturating_sub(prev.host_bytes());
        }
        self.used_bytes = self.used_bytes.saturating_add(snap_bytes);
        Some(sref)
    }
}
