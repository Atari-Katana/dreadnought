//! Host radix-tree prefix cache index with 64-token collision-safe blocks, path pinning,
//! GDSF eviction, queue/tool holds, and cost-ranked snapshot admission (`prefix_cache/prefix_index.*`).

use std::collections::{HashMap, HashSet};
use std::time::{SystemTime, UNIX_EPOCH};

use infernix_core::tuning::active_tuning;

use crate::error::{RuntimeError, RuntimeResult};
use crate::prefix_hash::{
    CacheCostModel, K_BLOCK_TOKENS, K_ROOT_LOOKUP_HASH, block_lookup_hash, block_lookup_hashes,
};
pub use crate::prefix_types::{
    AdmissionChoice, CopyState, K_MAX_QUEUE_HOLDS, K_NO_ID, MatchCandidate, MatchResult, NodeRef,
    PrefixIndexConfig, PrefixNode, PrefixSnapshot, SnapshotKind, SnapshotRef,
};

pub struct PrefixCacheIndex {
    config: PrefixIndexConfig,
    nodes: Vec<PrefixNode>,
    free_nodes: Vec<u32>,
    snapshots: Vec<PrefixSnapshot>,
    free_snapshots: Vec<u32>,
    roots_by_hash: HashMap<(u32, u64), Vec<u32>>,
    root_snapshots: Vec<u32>,
    queue_holds: Vec<u32>,
    evicted_snapshots: Vec<SnapshotRef>,
    inflation: f64,
    used_host_slabs: u32,
}

impl PrefixCacheIndex {
    pub fn new(config: PrefixIndexConfig) -> RuntimeResult<Self> {
        if config.max_nodes == 0 || config.max_snapshots == 0 {
            return Err(RuntimeError::InvalidOptions(
                "prefix cache requires non-zero node and snapshot capacity".into(),
            ));
        }
        let max_n = config.max_nodes as usize;
        let max_s = config.max_snapshots as usize;
        Ok(Self {
            config,
            nodes: vec![PrefixNode::default(); max_n],
            free_nodes: (0..max_n as u32).rev().collect(),
            snapshots: vec![PrefixSnapshot::default(); max_s],
            free_snapshots: (0..max_s as u32).rev().collect(),
            roots_by_hash: HashMap::new(),
            root_snapshots: Vec::new(),
            queue_holds: Vec::new(),
            evicted_snapshots: Vec::new(),
            inflation: 0.0,
            used_host_slabs: 0,
        })
    }

    pub fn drain_evicted(&mut self) -> Vec<SnapshotRef> {
        std::mem::take(&mut self.evicted_snapshots)
    }

    pub fn set_cost(&mut self, cost: CacheCostModel) {
        self.config.cost = cost;
        for idx in 0..self.snapshots.len() {
            if self.snapshots[idx].occupied {
                self.update_priority(idx);
            }
        }
    }

    pub fn set_queue_holds(&mut self, holds: &[SnapshotRef]) {
        self.queue_holds.clear();
        for &r in holds.iter().take(K_MAX_QUEUE_HOLDS) {
            if r.valid()
                && let Some(s) = self.snapshots.get(r.index as usize)
                && s.occupied
                && s.generation == r.generation
            {
                self.queue_holds.push(r.index);
            }
        }
    }

    pub fn set_tool_hold(&mut self, snap: SnapshotRef, until_ms: Option<u64>) -> bool {
        let Some(s) = self.snapshot_mut(snap) else {
            return false;
        };
        s.tool_hold_until_ms = until_ms;
        true
    }

    pub fn now_epoch_ms() -> u64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_millis() as u64)
    }

    pub fn hold_for_tool_call(&mut self, snap: SnapshotRef, now_ms: u64) -> bool {
        let hold_ms = active_tuning().runtime.tool_call_hold_ms;
        self.set_tool_hold(snap, Some(now_ms.saturating_add(hold_ms)))
    }

    pub fn hold_for_next_turn(&mut self, snap: SnapshotRef, now_ms: u64) -> bool {
        let quiet_ms = active_tuning().runtime.next_turn_quiet_ms;
        self.set_tool_hold(snap, Some(now_ms.saturating_add(quiet_ms)))
    }

    pub fn insert_blocks(&mut self, tokens: &[i32], extras: &[u64]) -> RuntimeResult<Vec<NodeRef>> {
        let hashes = block_lookup_hashes(tokens, extras)?;
        let mut parent = K_NO_ID;
        let mut path = Vec::with_capacity(hashes.len());
        for (b, &h) in hashes.iter().enumerate() {
            let extra = if extras.is_empty() { 0 } else { extras[b] };
            let slice = &tokens[b * K_BLOCK_TOKENS..(b + 1) * K_BLOCK_TOKENS];
            if let Some(existing) = self.find_child_idx(parent, h, slice, extra) {
                parent = existing;
                path.push(NodeRef {
                    index: existing,
                    generation: self.nodes[existing as usize].generation,
                });
                continue;
            }
            if self.free_nodes.is_empty() {
                self.evict_one_unpinned_block();
            }
            let idx = self.free_nodes.pop().ok_or_else(|| {
                RuntimeError::CapacityRefused("prefix cache node table full".into())
            })?;
            let depth = if parent == K_NO_ID {
                1
            } else {
                self.nodes[parent as usize].depth + 1
            };
            let node_gen = self.nodes[idx as usize].generation;
            let node = &mut self.nodes[idx as usize];
            node.occupied = true;
            node.parent = parent;
            node.depth = depth;
            node.lookup_hash = h;
            node.extra = extra;
            node.tokens.copy_from_slice(slice);
            node.pins = 0;
            node.device_state = CopyState::Resident;
            node.host_state = CopyState::Resident;
            node.ssd_state = CopyState::Absent;
            node.children.clear();
            node.snapshots.clear();
            if parent != K_NO_ID {
                self.nodes[parent as usize].children.push(idx);
            }
            self.roots_by_hash.entry((parent, h)).or_default().push(idx);
            parent = idx;
            path.push(NodeRef {
                index: idx,
                generation: node_gen,
            });
        }
        Ok(path)
    }

    pub fn publish_snapshot(
        &mut self,
        tokens: &[i32],
        extras: &[u64],
        kind: SnapshotKind,
        slab_cost_count: u32,
    ) -> RuntimeResult<SnapshotRef> {
        let min_toks = infernix_core::tuning::active_tuning()
            .runtime
            .prefix_min_tokens
            .max(2);
        if tokens.len() < min_toks {
            return Err(RuntimeError::InvalidOptions(format!(
                "snapshot frontier must cover at least {min_toks} tokens"
            )));
        }
        let path = self.insert_blocks(tokens, extras)?;
        let anchor_idx = path.last().map_or(K_NO_ID, |n| n.index);
        let tail_start = path.len() * K_BLOCK_TOKENS;
        let tail = tokens[tail_start..].to_vec();
        let frontier = tokens.len() as u32;

        let mut hit_idx: Option<u32> = None;
        let cand_slice = if anchor_idx == K_NO_ID {
            self.root_snapshots.as_slice()
        } else {
            self.nodes[anchor_idx as usize].snapshots.as_slice()
        };
        for &s_idx in cand_slice {
            let s = &self.snapshots[s_idx as usize];
            if s.occupied && s.frontier == frontier && s.tail == tail {
                hit_idx = Some(s_idx);
                break;
            }
        }
        if let Some(s_idx) = hit_idx {
            let s = &mut self.snapshots[s_idx as usize];
            s.hits = s.hits.saturating_add(1);
            s.host_resident = true;
            let g = s.generation;
            self.update_priority(s_idx as usize);
            return Ok(SnapshotRef {
                index: s_idx,
                generation: g,
            });
        }

        let now_ms = Self::now_epoch_ms();
        while self.used_host_slabs + slab_cost_count > self.config.host_slabs {
            if !self.evict_one_host_snapshot(now_ms) {
                break;
            }
        }
        if self.free_snapshots.is_empty() && !self.evict_one_host_snapshot(now_ms) {
            return Err(RuntimeError::CapacityRefused(
                "prefix cache snapshot table full".into(),
            ));
        }
        let s_idx = self.free_snapshots.pop().ok_or_else(|| {
            RuntimeError::CapacityRefused("prefix cache snapshot table exhausted".into())
        })?;
        let snap_gen = self.snapshots[s_idx as usize].generation;
        self.snapshots[s_idx as usize] = PrefixSnapshot {
            occupied: true,
            generation: snap_gen,
            anchor_node: anchor_idx,
            frontier,
            tail,
            kind,
            hits: 1,
            pins: 0,
            superseded: false,
            device_slot: true,
            host_resident: true,
            ssd_resident: false,
            slab_cost_count: slab_cost_count.max(1),
            priority: 0.0,
            tool_hold_until_ms: None,
        };
        self.used_host_slabs = self.used_host_slabs.saturating_add(slab_cost_count.max(1));
        if anchor_idx != K_NO_ID {
            self.nodes[anchor_idx as usize].snapshots.push(s_idx);
        } else {
            self.root_snapshots.push(s_idx);
        }
        self.update_priority(s_idx as usize);
        Ok(SnapshotRef {
            index: s_idx,
            generation: snap_gen,
        })
    }

    pub fn match_prefix(&self, tokens: &[i32], extras: &[u64]) -> RuntimeResult<MatchResult> {
        let mut res = MatchResult::default();
        let min_toks = infernix_core::tuning::active_tuning()
            .runtime
            .prefix_min_tokens
            .max(2);
        if tokens.len() < min_toks {
            return Ok(res);
        }
        let max_blocks = (tokens.len() - 1) / K_BLOCK_TOKENS;
        let mut parent = K_NO_ID;
        let mut parent_hash = K_ROOT_LOOKUP_HASH;
        let (mut host_only, mut ssd_only) = (0u32, 0u32);

        for &si in &self.root_snapshots {
            let s = &self.snapshots[si as usize];
            if s.occupied
                && s.frontier <= (tokens.len() as u32 - 1)
                && tokens[..s.frontier as usize] == s.tail[..]
            {
                res.candidates.push(MatchCandidate {
                    snapshot: SnapshotRef {
                        index: si,
                        generation: s.generation,
                    },
                    frontier: s.frontier,
                    path_blocks: 0,
                    host_only_blocks: 0,
                    ssd_only_blocks: 0,
                    tail_len: s.tail.len() as u32,
                    restore_bytes: 0,
                    ssd_bytes: 0,
                });
            }
        }

        for b in 0..max_blocks {
            let extra = if extras.is_empty() { 0 } else { extras[b] };
            let slice = &tokens[b * K_BLOCK_TOKENS..(b + 1) * K_BLOCK_TOKENS];
            let h = block_lookup_hash(parent_hash, slice, extra);
            let Some(child) = self.find_child_idx(parent, h, slice, extra) else {
                break;
            };
            let n = &self.nodes[child as usize];
            if n.device_state == CopyState::Absent {
                if n.host_state == CopyState::Resident {
                    host_only += 1;
                } else if n.ssd_state == CopyState::Resident {
                    ssd_only += 1;
                }
            }
            res.path.push(NodeRef {
                index: child,
                generation: n.generation,
            });
            for &si in &n.snapshots {
                let s = &self.snapshots[si as usize];
                if !s.occupied || s.frontier >= tokens.len() as u32 {
                    continue;
                }
                let tbegin = (s.frontier as usize).saturating_sub(s.tail.len());
                if tbegin + s.tail.len() <= tokens.len()
                    && tokens[tbegin..tbegin + s.tail.len()] == s.tail[..]
                {
                    res.candidates.push(MatchCandidate {
                        snapshot: SnapshotRef {
                            index: si,
                            generation: s.generation,
                        },
                        frontier: s.frontier,
                        path_blocks: n.depth,
                        host_only_blocks: host_only,
                        ssd_only_blocks: ssd_only,
                        tail_len: s.tail.len() as u32,
                        restore_bytes: u64::from(host_only) * 4096,
                        ssd_bytes: u64::from(ssd_only) * 4096,
                    });
                }
            }
            parent = child;
            parent_hash = h;
        }
        res.candidates.sort_by(|a, b| b.frontier.cmp(&a.frontier));
        Ok(res)
    }

    pub fn choose_admission(&self, matches: &MatchResult, prompt_tokens: u32) -> AdmissionChoice {
        let cold = self.config.cost.prefill_seconds(0, prompt_tokens);
        let mut best = AdmissionChoice {
            candidate_idx: None,
            predicted_seconds: cold,
        };
        for (idx, cand) in matches.candidates.iter().enumerate() {
            let rem = prompt_tokens.saturating_sub(cand.frontier);
            let cost = self.config.cost.prefill_seconds(cand.frontier, rem)
                + self.config.cost.restore_seconds(cand.restore_bytes)
                + self.config.cost.ssd_seconds(cand.ssd_bytes);
            if cost < best.predicted_seconds {
                best = AdmissionChoice {
                    candidate_idx: Some(idx),
                    predicted_seconds: cost,
                };
            }
        }
        best
    }

    pub fn pin_path(&mut self, snap: SnapshotRef) -> bool {
        let Some(anchor) = self.snapshot_mut(snap).map(|s| {
            s.pins += 1;
            s.hits = s.hits.saturating_add(1);
            s.anchor_node
        }) else {
            return false;
        };
        self.update_priority(snap.index as usize);
        let mut cur = anchor;
        while cur != K_NO_ID {
            self.nodes[cur as usize].pins += 1;
            cur = self.nodes[cur as usize].parent;
        }
        true
    }

    pub fn unpin_path(&mut self, snap: SnapshotRef) -> bool {
        let Some(anchor) = self.snapshot_mut(snap).map(|s| {
            s.pins = s.pins.saturating_sub(1);
            s.anchor_node
        }) else {
            return false;
        };
        let mut cur = anchor;
        while cur != K_NO_ID {
            self.nodes[cur as usize].pins = self.nodes[cur as usize].pins.saturating_sub(1);
            cur = self.nodes[cur as usize].parent;
        }
        true
    }

    pub fn evict_one_host_snapshot(&mut self, now_ms: u64) -> bool {
        self.evict_one_matching(Some(now_ms))
    }

    pub fn evict_one_host_snapshot_forced(&mut self) -> bool {
        self.evict_one_matching(None)
    }

    fn evict_one_matching(&mut self, now_ms: Option<u64>) -> bool {
        let held: HashSet<u32> = if now_ms.is_some() { self.queue_holds.iter().copied().collect() } else { HashSet::new() };
        let victim = self
            .snapshots
            .iter()
            .enumerate()
            .filter(|(i, s)| {
                s.occupied
                    && s.pins == 0
                    && now_ms.is_none_or(|ts| !held.contains(&(*i as u32)) && s.tool_hold_until_ms.is_none_or(|t| ts >= t))
            })
            .min_by(|a, b| {
                a.1.superseded.cmp(&b.1.superseded).reverse().then_with(|| {
                    a.1.priority.partial_cmp(&b.1.priority).unwrap_or(std::cmp::Ordering::Equal)
                })
            })
            .map(|(i, _)| i as u32);
        let Some(v) = victim else { return false; };
        self.inflation = self.inflation.max(self.snapshots[v as usize].priority);
        self.remove_snapshot_idx(v);
        true
    }

    pub fn snapshot_count(&self) -> usize {
        self.snapshots.iter().filter(|s| s.occupied).count()
    }

    pub fn node_count(&self) -> usize {
        self.nodes.iter().filter(|n| n.occupied).count()
    }

    fn snapshot_mut(&mut self, snap: SnapshotRef) -> Option<&mut PrefixSnapshot> {
        let s = self.snapshots.get_mut(snap.index as usize)?;
        (s.occupied && s.generation == snap.generation).then_some(s)
    }

    fn update_priority(&mut self, idx: usize) {
        let s = &mut self.snapshots[idx];
        let benefit = self.config.cost.prefill_seconds(0, s.frontier).max(1e-6);
        let size = f64::from(s.slab_cost_count.max(1));
        s.priority = self.inflation + (f64::from(s.hits.max(1)) * benefit) / size;
    }

    fn find_child_idx(&self, parent: u32, h: u64, slice: &[i32], extra: u64) -> Option<u32> {
        let list = self.roots_by_hash.get(&(parent, h))?;
        for &idx in list {
            let n = &self.nodes[idx as usize];
            if n.occupied && n.extra == extra && n.tokens[..] == slice[..] {
                return Some(idx);
            }
        }
        None
    }

    fn remove_snapshot_idx(&mut self, s_idx: u32) {
        let s = &mut self.snapshots[s_idx as usize];
        let (anchor, slabs, snap_gen) = (s.anchor_node, s.slab_cost_count, s.generation);
        s.occupied = false;
        s.generation = snap_gen.wrapping_add(1);
        s.tail.clear();
        self.evicted_snapshots.push(SnapshotRef { index: s_idx, generation: snap_gen });
        self.used_host_slabs = self.used_host_slabs.saturating_sub(slabs);
        self.free_snapshots.push(s_idx);
        if anchor != K_NO_ID {
            self.nodes[anchor as usize].snapshots.retain(|&x| x != s_idx);
        } else {
            self.root_snapshots.retain(|&x| x != s_idx);
        }
    }

    fn evict_one_unpinned_block(&mut self) {
        let leaf = self
            .nodes
            .iter()
            .enumerate()
            .filter(|(_, n)| {
                n.occupied && n.pins == 0 && n.children.is_empty() && n.snapshots.is_empty()
            })
            .map(|(i, n)| (i as u32, n.depth))
            .max_by_key(|(_, d)| *d)
            .map(|(i, _)| i);
        if let Some(idx) = leaf {
            let p = self.nodes[idx as usize].parent;
            let h = self.nodes[idx as usize].lookup_hash;
            self.nodes[idx as usize].occupied = false;
            self.nodes[idx as usize].generation = self.nodes[idx as usize].generation.wrapping_add(1);
            if p != K_NO_ID {
                self.nodes[p as usize].children.retain(|&c| c != idx);
            }
            if let Some(list) = self.roots_by_hash.get_mut(&(p, h)) {
                list.retain(|&c| c != idx);
                if list.is_empty() {
                    self.roots_by_hash.remove(&(p, h));
                }
            }
            self.free_nodes.push(idx);
        }
    }
}
