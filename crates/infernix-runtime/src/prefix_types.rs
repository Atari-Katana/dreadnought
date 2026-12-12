//! Value types, references, and match descriptors for `PrefixCacheIndex`.

use crate::prefix_hash::{CacheCostModel, K_BLOCK_TOKENS};

pub const K_NO_ID: u32 = u32::MAX;
pub const K_MAX_QUEUE_HOLDS: usize = 32;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct NodeRef {
    pub index: u32,
    pub generation: u32,
}

impl NodeRef {
    pub const INVALID: Self = Self {
        index: K_NO_ID,
        generation: 0,
    };
    pub const fn valid(self) -> bool {
        self.index != K_NO_ID
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SnapshotRef {
    pub index: u32,
    pub generation: u32,
}

impl SnapshotRef {
    pub const INVALID: Self = Self {
        index: K_NO_ID,
        generation: 0,
    };
    pub const fn valid(self) -> bool {
        self.index != K_NO_ID
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CopyState {
    Absent,
    Filling,
    Resident,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SnapshotKind {
    Tap,
    Endpoint,
    OutputBoundary,
    Boundary,
}

#[derive(Debug, Clone)]
pub struct PrefixIndexConfig {
    pub max_nodes: u32,
    pub max_snapshots: u32,
    pub host_slabs: u32,
    pub cost: CacheCostModel,
}

impl Default for PrefixIndexConfig {
    fn default() -> Self {
        let rt = &infernix_core::tuning::active_tuning().runtime;
        Self {
            max_nodes: rt.prefix_max_nodes,
            max_snapshots: rt.prefix_max_snapshots,
            host_slabs: rt.prefix_host_slabs,
            cost: CacheCostModel::default(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct PrefixNode {
    pub occupied: bool,
    pub generation: u32,
    pub parent: u32,
    pub depth: u32,
    pub lookup_hash: u64,
    pub extra: u64,
    pub tokens: [i32; K_BLOCK_TOKENS],
    pub pins: u32,
    pub device_state: CopyState,
    pub host_state: CopyState,
    pub ssd_state: CopyState,
    pub children: Vec<u32>,
    pub snapshots: Vec<u32>,
}

impl Default for PrefixNode {
    fn default() -> Self {
        Self {
            occupied: false,
            generation: 1,
            parent: K_NO_ID,
            depth: 0,
            lookup_hash: 0,
            extra: 0,
            tokens: [0; K_BLOCK_TOKENS],
            pins: 0,
            device_state: CopyState::Absent,
            host_state: CopyState::Absent,
            ssd_state: CopyState::Absent,
            children: Vec::new(),
            snapshots: Vec::new(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct PrefixSnapshot {
    pub occupied: bool,
    pub generation: u32,
    pub anchor_node: u32,
    pub frontier: u32,
    pub tail: Vec<i32>,
    pub kind: SnapshotKind,
    pub hits: u32,
    pub pins: u32,
    pub superseded: bool,
    pub device_slot: bool,
    pub host_resident: bool,
    pub ssd_resident: bool,
    pub slab_cost_count: u32,
    pub priority: f64,
    pub tool_hold_until_ms: Option<u64>,
}

impl Default for PrefixSnapshot {
    fn default() -> Self {
        Self {
            occupied: false,
            generation: 1,
            anchor_node: K_NO_ID,
            frontier: 0,
            tail: Vec::new(),
            kind: SnapshotKind::Tap,
            hits: 1,
            pins: 0,
            superseded: false,
            device_slot: false,
            host_resident: false,
            ssd_resident: false,
            slab_cost_count: 1,
            priority: 0.0,
            tool_hold_until_ms: None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct MatchCandidate {
    pub snapshot: SnapshotRef,
    pub frontier: u32,
    pub path_blocks: u32,
    pub host_only_blocks: u32,
    pub ssd_only_blocks: u32,
    pub tail_len: u32,
    pub restore_bytes: u64,
    pub ssd_bytes: u64,
}

#[derive(Debug, Clone, Default)]
pub struct MatchResult {
    pub path: Vec<NodeRef>,
    pub candidates: Vec<MatchCandidate>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdmissionChoice {
    pub candidate_idx: Option<usize>,
    pub predicted_seconds: f64,
}
