use crate::node::{NodeId, PageEdge, RadixNode, TokenEdge};
use ahash::AHashMap;
use dreadnought_core::{
    BlockTable, DreadnoughtError, KvSlabAllocator, PageId, PageRelocation, Result,
};
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::sync::Arc;

/// Result of matching a prompt against the RadixTree.
#[derive(Debug, Clone)]
pub struct PrefixMatch {
    /// Deepest matched node in the tree (locked if acquired via `RadixCache::acquire_prefix`).
    pub matched_node: NodeId,
    /// Number of prefix tokens matched (always a multiple of `tokens_per_page`).
    pub matched_token_len: usize,
    /// Contiguous physical KV `BlockTable` ready to pass directly into PagedAttention.
    pub block_table: BlockTable,
}

pub struct RadixTree {
    slab: Arc<KvSlabAllocator>,
    tokens_per_page: usize,
    nodes: Vec<Option<RadixNode>>,
    free_slots: Vec<NodeId>,
    clock_tick: u64,
    cached_page_count: usize,
}

impl RadixTree {
    pub fn new(slab: Arc<KvSlabAllocator>) -> Self {
        let tokens_per_page = slab.geometry().tokens_per_page;
        assert!(tokens_per_page > 0, "tokens_per_page must be non-zero");
        let mut nodes = Vec::with_capacity(1024);
        nodes.push(Some(RadixNode::new_root()));
        Self {
            slab,
            tokens_per_page,
            nodes,
            free_slots: Vec::new(),
            clock_tick: 1,
            cached_page_count: 0,
        }
    }

    #[inline]
    pub fn tokens_per_page(&self) -> usize {
        self.tokens_per_page
    }

    #[inline]
    pub fn cached_page_count(&self) -> usize {
        self.cached_page_count
    }

    #[inline]
    fn next_tick(&mut self) -> u64 {
        self.clock_tick += 1;
        self.clock_tick
    }

    fn alloc_node(&mut self, mut node: RadixNode) -> NodeId {
        if let Some(id) = self.free_slots.pop() {
            node.id = id;
            self.nodes[id.0 as usize] = Some(node);
            id
        } else {
            let id = NodeId(self.nodes.len() as u32);
            node.id = id;
            self.nodes.push(Some(node));
            id
        }
    }

    #[inline]
    fn node(&self, id: NodeId) -> &RadixNode {
        self.nodes[id.0 as usize]
            .as_ref()
            .expect("dangling NodeId in RadixTree")
    }

    #[inline]
    fn node_mut(&mut self, id: NodeId) -> &mut RadixNode {
        self.nodes[id.0 as usize]
            .as_mut()
            .expect("dangling NodeId in RadixTree")
    }

    /// Walks the radix tree along `tokens`, splitting any compressed edge if a page-aligned
    /// divergence occurs mid-edge, and returns the matched `BlockTable`.
    pub fn match_prefix(&mut self, tokens: &[u32], lock_matched_path: bool) -> PrefixMatch {
        let mut block_table = BlockTable::new();
        let (matched_node, matched_token_len) =
            self.match_prefix_inner(tokens, lock_matched_path, Some(&mut block_table));
        PrefixMatch {
            matched_node,
            matched_token_len,
            block_table,
        }
    }

    /// Internal prefix match that skips allocating/populating a `BlockTable`.
    pub(crate) fn match_prefix_len_only(&mut self, tokens: &[u32]) -> (NodeId, usize) {
        self.match_prefix_inner(tokens, false, None)
    }

    #[inline]
    fn match_prefix_inner(
        &mut self,
        tokens: &[u32],
        lock_matched_path: bool,
        mut block_table: Option<&mut BlockTable>,
    ) -> (NodeId, usize) {
        let aligned_len = (tokens.len() / self.tokens_per_page) * self.tokens_per_page;
        let aligned_tokens = &tokens[..aligned_len];
        let tick = self.next_tick();
        let mut curr = NodeId::ROOT;
        let mut cursor = 0usize;

        while cursor < aligned_tokens.len() {
            let first_tok = aligned_tokens[cursor];
            let Some(&child_id) = self.node(curr).children.get(&first_tok) else {
                break;
            };
            let shared_tokens = {
                let child = self.node(child_id);
                common_prefix_len(&child.edge_tokens, &aligned_tokens[cursor..])
            };
            // Quantize shared match down to whole physical KV pages
            let shared_pages = shared_tokens / self.tokens_per_page;
            let shared_aligned_tokens = shared_pages * self.tokens_per_page;
            if shared_aligned_tokens == 0 {
                break;
            }
            let child_edge_len = self.node(child_id).edge_tokens.len();
            let next_node = if shared_aligned_tokens < child_edge_len {
                // Mid-edge divergence on a page boundary: split `child_id` cleanly
                self.split_node(child_id, shared_pages, tick)
            } else {
                child_id
            };
            {
                let matched = self.node_mut(next_node);
                matched.last_access_tick = tick;
                matched.hit_count += 1;
                if let Some(bt) = block_table.as_deref_mut() {
                    bt.extend_from_slice(&matched.edge_pages);
                }
            }
            curr = next_node;
            cursor += shared_aligned_tokens;
        }

        if lock_matched_path {
            self.inc_lock_ref_to_root(curr);
        }

        (curr, cursor)
    }

    /// Splits `child_id` at `split_pages` from its parent, inserting an intermediate parent node
    /// without reallocating or copying physical VRAM pages.
    fn split_node(&mut self, child_id: NodeId, split_pages: usize, tick: u64) -> NodeId {
        let split_tokens = split_pages * self.tokens_per_page;
        let (
            parent_id,
            prefix_tokens,
            suffix_tokens,
            prefix_pages,
            suffix_pages,
            child_locks,
            child_pinned,
        ) = {
            let child = self.node(child_id);
            let parent_id = child.parent.expect("cannot split ROOT");
            let prefix_tokens = TokenEdge::from_slice(&child.edge_tokens[..split_tokens]);
            let suffix_tokens = TokenEdge::from_slice(&child.edge_tokens[split_tokens..]);
            let prefix_pages = PageEdge::from_slice(&child.edge_pages[..split_pages]);
            let suffix_pages = PageEdge::from_slice(&child.edge_pages[split_pages..]);
            (
                parent_id,
                prefix_tokens,
                suffix_tokens,
                prefix_pages,
                suffix_pages,
                child.lock_ref,
                child.pinned,
            )
        };
        let first_prefix_tok = prefix_tokens[0];
        let first_suffix_tok = suffix_tokens[0];

        // Create intermediate split node inheriting active lock count & pin state of downstream child
        let mut mid_node =
            RadixNode::new_child(NodeId(0), parent_id, prefix_tokens, prefix_pages, tick);
        mid_node.lock_ref = child_locks;
        mid_node.pinned = child_pinned;
        mid_node.children.insert(first_suffix_tok, child_id);
        let mid_id = self.alloc_node(mid_node);

        // Rewire original child to hold only the suffix
        {
            let child = self.node_mut(child_id);
            child.parent = Some(mid_id);
            child.edge_tokens = suffix_tokens;
            child.edge_pages = suffix_pages;
        }
        // Point original parent to the new intermediate `mid_id`
        self.node_mut(parent_id)
            .children
            .insert(first_prefix_tok, mid_id);
        mid_id
    }

    /// Inserts a completed sequence's full `(tokens, pages)` into the RadixTree.
    /// Returns the number of newly cached pages added to the tree.
    pub fn insert_prefix(&mut self, tokens: &[u32], pages: &[PageId]) -> Result<usize> {
        let full_pages = tokens.len() / self.tokens_per_page;
        let usable_pages = full_pages.min(pages.len());
        if usable_pages == 0 {
            return Ok(0);
        }
        let aligned_token_len = usable_pages * self.tokens_per_page;
        let aligned_tokens = &tokens[..aligned_token_len];
        let aligned_pages = &pages[..usable_pages];

        // Reuse `match_prefix_len_only` (including automatic mid-edge splitting) to find exact insertion point
        let (parent_id, matched_token_len) = self.match_prefix_len_only(aligned_tokens);
        let matched_pages = matched_token_len / self.tokens_per_page;
        if matched_pages == usable_pages {
            return Ok(0); // Entire sequence is already cached
        }

        let rem_tokens = TokenEdge::from_slice(&aligned_tokens[matched_token_len..]);
        let rem_pages = PageEdge::from_slice(&aligned_pages[matched_pages..]);

        // Acquire tree-ownership slab references on all newly inserted physical pages
        let mut retained_count = 0usize;
        for &page in &rem_pages {
            if let Err(err) = self.slab.retain_page(page) {
                for &prev in &rem_pages[..retained_count] {
                    let _ = self.slab.release_page(prev);
                }
                return Err(err);
            }
            retained_count += 1;
        }

        let tick = self.next_tick();
        let first_tok = rem_tokens[0];
        let leaf = RadixNode::new_child(NodeId(0), parent_id, rem_tokens, rem_pages, tick);
        let leaf_id = self.alloc_node(leaf);
        self.node_mut(parent_id).children.insert(first_tok, leaf_id);
        self.cached_page_count += retained_count;
        Ok(retained_count)
    }

    /// Evicts up to `target_pages` physical KV pages in strict LRU leaf-first order.
    pub fn evict_lru(&mut self, target_pages: usize) -> Result<usize> {
        if target_pages == 0 || self.cached_page_count == 0 {
            return Ok(0);
        }
        let mut heap: BinaryHeap<Reverse<(u64, u32)>> = BinaryHeap::new();
        for slot in self.nodes.iter().flatten() {
            if slot.is_evictable_leaf() {
                heap.push(Reverse((slot.last_access_tick, slot.id.0)));
            }
        }
        let mut evicted_pages = 0usize;
        while evicted_pages < target_pages {
            let Some(Reverse((_, raw_id))) = heap.pop() else {
                break;
            };
            let node_id = NodeId(raw_id);
            let Some(node_ref) = self.nodes[node_id.0 as usize].as_ref() else {
                continue;
            };
            if !node_ref.is_evictable_leaf() {
                continue;
            }
            let removed = self.nodes[node_id.0 as usize].take().unwrap();
            self.free_slots.push(node_id);
            let first_tok = removed.edge_tokens[0];
            let parent_id = removed.parent.expect("leaf always has parent");

            for page in removed.edge_pages {
                self.slab.release_page(page)?;
                evicted_pages += 1;
                self.cached_page_count = self.cached_page_count.saturating_sub(1);
            }

            let parent = self.node_mut(parent_id);
            parent.children.remove(&first_tok);
            if parent.is_evictable_leaf() {
                heap.push(Reverse((parent.last_access_tick, parent.id.0)));
            }
        }
        Ok(evicted_pages)
    }

    /// Increments `lock_ref` from `node_id` up to `ROOT` so inflight decode cannot be evicted.
    pub fn inc_lock_ref_to_root(&mut self, mut curr: NodeId) {
        while curr != NodeId::ROOT {
            let n = self.node_mut(curr);
            n.lock_ref = n.lock_ref.saturating_add(1);
            curr = n.parent.expect("non-root node must have parent");
        }
    }

    /// Decrements `lock_ref` from `node_id` up to `ROOT` when a request completes.
    pub fn dec_lock_ref_to_root(&mut self, mut curr: NodeId) {
        while curr != NodeId::ROOT {
            let n = self.node_mut(curr);
            debug_assert!(n.lock_ref > 0, "RadixNode lock_ref underflow");
            n.lock_ref = n.lock_ref.saturating_sub(1);
            curr = n.parent.expect("non-root node must have parent");
        }
    }

    /// Pins or unpins an entire prefix path (`node_id` -> `ROOT`) both in the RadixTree
    /// and inside the underlying `KvSlabAllocator`.
    pub fn set_path_pinned(&mut self, mut curr: NodeId, pinned: bool) -> Result<()> {
        while curr != NodeId::ROOT {
            let pages: PageEdge = {
                let n = self.node_mut(curr);
                n.pinned = pinned;
                n.edge_pages.clone()
            };
            for page in pages {
                self.slab.set_pinned(page, pinned)?;
            }
            curr = self.node(curr).parent.expect("non-root node must have parent");
        }
        Ok(())
    }

    /// Synchronizes all cached `PageId` handles after `KvSlabAllocator::plan_compaction()`.
    pub fn apply_relocations(&mut self, relocations: &[PageRelocation]) {
        if relocations.is_empty() {
            return;
        }
        let mut remap: AHashMap<PageId, PageId> = AHashMap::with_capacity(relocations.len());
        for rel in relocations {
            remap.insert(rel.src_page, rel.dst_page);
        }
        for node in self.nodes.iter_mut().flatten() {
            for page in &mut node.edge_pages {
                if let Some(&dst) = remap.get(page) {
                    *page = dst;
                }
            }
        }
    }

    /// Allocates `count` physical pages from the slab, automatically evicting unlocked LRU
    /// radix leaves if VRAM pressure blocks initial allocation.
    pub fn alloc_pages_with_eviction(&mut self, count: usize) -> Result<BlockTable> {
        match self.slab.alloc_pages(count) {
            Ok(pages) => Ok(pages),
            Err(DreadnoughtError::SlabOutOfMemory { available, .. }) => {
                let deficit = count.saturating_sub(available);
                let target_evict = deficit + (deficit / 4).max(4);
                self.evict_lru(target_evict)?;
                self.slab.alloc_pages(count)
            }
            Err(other) => Err(other),
        }
    }
}

#[inline]
fn common_prefix_len(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}
