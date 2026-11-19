pub mod node;
pub mod tree;

pub use node::{NodeId, PageEdge, RadixNode, TokenEdge};
pub use tree::{PrefixMatch, RadixTree};

use dreadnought_core::{
    BlockTable, DreadnoughtError, KvSlabAllocator, PageId, PageRelocation, Result,
};
use parking_lot::Mutex;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;

/// Thread-safe RadixAttention manager shared across `dreadnought-sched`,
/// `dreadnought-speculate`, and `dreadnought-warden`.
#[derive(Clone)]
pub struct RadixCache {
    inner: Arc<Mutex<RadixTree>>,
    slab: Arc<KvSlabAllocator>,
    lookups: Arc<AtomicU64>,
    hit_tokens: Arc<AtomicU64>,
    queried_tokens: Arc<AtomicU64>,
    cached_pages: Arc<AtomicUsize>,
}

/// RAII lease returned to the scheduler when a request begins prefill/decode.
/// Dropping the lease automatically releases `lock_ref` along the matched prefix path.
pub struct PrefixLease {
    cache: RadixCache,
    pub matched_node: NodeId,
    pub matched_token_len: usize,
    pub block_table: BlockTable,
    released: bool,
}

impl PrefixLease {
    /// Explicitly commits newly generated `(full_tokens, full_pages)` back into the RadixCache
    /// and unlocks the leased prefix path in a single lock acquisition.
    pub fn finish_and_insert(mut self, full_tokens: &[u32], full_pages: &[PageId]) -> Result<usize> {
        let mut tree = self.cache.inner.lock();
        let inserted = tree.insert_prefix(full_tokens, full_pages)?;
        self.cache
            .cached_pages
            .store(tree.cached_page_count(), Ordering::Relaxed);
        if !self.released {
            tree.dec_lock_ref_to_root(self.matched_node);
            self.released = true;
        }
        Ok(inserted)
    }
}

impl Drop for PrefixLease {
    fn drop(&mut self) {
        if !self.released && self.matched_node != NodeId::ROOT {
            self.cache
                .inner
                .lock()
                .dec_lock_ref_to_root(self.matched_node);
            self.released = true;
        }
    }
}

impl RadixCache {
    pub fn new(slab: Arc<KvSlabAllocator>) -> Self {
        Self {
            inner: Arc::new(Mutex::new(RadixTree::new(slab.clone()))),
            slab,
            lookups: Arc::new(AtomicU64::new(0)),
            hit_tokens: Arc::new(AtomicU64::new(0)),
            queried_tokens: Arc::new(AtomicU64::new(0)),
            cached_pages: Arc::new(AtomicUsize::new(0)),
        }
    }

    #[inline]
    pub fn slab(&self) -> &Arc<KvSlabAllocator> {
        &self.slab
    }

    /// Matches the longest page-aligned prefix for `prompt_tokens`, locks the ancestor chain,
    /// and returns an RAII `PrefixLease` containing the ready-to-run `BlockTable`.
    pub fn acquire_prefix(&self, prompt_tokens: &[u32]) -> PrefixLease {
        let matched = self.inner.lock().match_prefix(prompt_tokens, true);
        self.lookups.fetch_add(1, Ordering::Relaxed);
        self.queried_tokens
            .fetch_add(prompt_tokens.len() as u64, Ordering::Relaxed);
        self.hit_tokens
            .fetch_add(matched.matched_token_len as u64, Ordering::Relaxed);
        PrefixLease {
            cache: self.clone(),
            matched_node: matched.matched_node,
            matched_token_len: matched.matched_token_len,
            block_table: matched.block_table,
            released: false,
        }
    }

    /// Cumulative token-level RadixAttention prefix cache hit ratio in `[0.0, 1.0]`.
    pub fn hit_rate(&self) -> f64 {
        let q = self.queried_tokens.load(Ordering::Relaxed);
        if q == 0 {
            return 0.0;
        }
        (self.hit_tokens.load(Ordering::Relaxed) as f64) / (q as f64)
    }

    /// Allocates `count` KV pages for new prefill/decode tokens, automatically evicting
    /// unlocked LRU RadixTree leaves if the physical slab is full.
    pub fn alloc_pages_or_evict(&self, count: usize) -> Result<BlockTable> {
        match self.slab.alloc_pages(count) {
            Ok(pages) => Ok(pages),
            Err(DreadnoughtError::SlabOutOfMemory { .. }) => {
                let mut tree = self.inner.lock();
                let res = tree.alloc_pages_with_eviction(count);
                self.cached_pages
                    .store(tree.cached_page_count(), Ordering::Relaxed);
                res
            }
            Err(other) => Err(other),
        }
    }

    /// Directly inserts a `(tokens, pages)` sequence without an active lease (e.g., warmup prefill).
    pub fn insert(&self, tokens: &[u32], pages: &[PageId]) -> Result<usize> {
        let mut tree = self.inner.lock();
        let res = tree.insert_prefix(tokens, pages);
        self.cached_pages
            .store(tree.cached_page_count(), Ordering::Relaxed);
        res
    }

    /// Invoked by `dreadnought-warden` when VRAM utilization crosses high-water mark (e.g. 92%).
    pub fn evict_lru_pages(&self, target_pages: usize) -> Result<usize> {
        let mut tree = self.inner.lock();
        let res = tree.evict_lru(target_pages);
        self.cached_pages
            .store(tree.cached_page_count(), Ordering::Relaxed);
        res
    }

    /// Pins a prompt prefix in both the RadixTree and `KvSlabAllocator` so system prompts stay resident.
    pub fn pin_prefix(&self, prompt_tokens: &[u32]) -> Result<NodeId> {
        let mut tree = self.inner.lock();
        let (matched_node, _) = tree.match_prefix_len_only(prompt_tokens);
        tree.set_path_pinned(matched_node, true)?;
        Ok(matched_node)
    }

    /// Unpins a previously pinned prefix path (`matched_node -> ROOT`) in both `RadixTree`
    /// and `KvSlabAllocator`, returning those pages to normal LRU eviction eligibility.
    pub fn unpin_prefix(&self, prompt_tokens: &[u32]) -> Result<NodeId> {
        let mut tree = self.inner.lock();
        let (matched_node, matched_token_len) = tree.match_prefix_len_only(prompt_tokens);
        if matched_token_len > 0 {
            tree.set_path_pinned(matched_node, false)?;
        }
        Ok(matched_node)
    }

    /// Returns `true` if all full pages of `prompt_tokens` are already resident in `RadixTree`.
    pub fn is_fully_cached(&self, prompt_tokens: &[u32]) -> bool {
        let mut tree = self.inner.lock();
        let tpp = tree.tokens_per_page();
        let aligned_len = (prompt_tokens.len() / tpp) * tpp;
        if aligned_len == 0 {
            return true;
        }
        let (_, matched_token_len) = tree.match_prefix_len_only(&prompt_tokens[..aligned_len]);
        matched_token_len >= aligned_len
    }

    /// Runs a synchronized Warden VRAM compaction pass: computes relocations on the slab
    /// and immediately remaps all cached `PageId` edges inside the RadixTree.
    pub fn compact_and_remap(&self, max_moves: usize) -> Vec<PageRelocation> {
        let mut tree = self.inner.lock();
        let moves = self.slab.plan_compaction(max_moves);
        tree.apply_relocations(&moves);
        moves
    }

    #[inline]
    pub fn cached_page_count(&self) -> usize {
        self.cached_pages.load(Ordering::Relaxed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dreadnought_core::{DType, KvSlabGeometry};

    fn make_test_cache(total_pages: usize) -> RadixCache {
        let geom = KvSlabGeometry {
            num_pages: total_pages,
            tokens_per_page: 4,
            num_layers: 4,
            num_kv_heads: 2,
            head_dim: 64,
            dtype: DType::F16,
        };
        let slab = Arc::new(KvSlabAllocator::new_host_mock(geom));
        RadixCache::new(slab)
    }

    fn release_working_table(cache: &RadixCache, pages: &[PageId]) {
        for &p in pages {
            cache.slab().release_page(p).unwrap();
        }
    }

    #[test]
    fn test_prefix_sharing_and_mid_edge_splitting() {
        let cache = make_test_cache(16);
        let tokens_a: Vec<u32> = (1..=12).collect();
        let pages_a = cache.alloc_pages_or_evict(3).unwrap();
        assert_eq!(cache.insert(&tokens_a, &pages_a).unwrap(), 3);
        release_working_table(&cache, &pages_a);
        assert_eq!(cache.cached_page_count(), 3);
        assert!(cache.is_fully_cached(&tokens_a));

        let mut tokens_b: Vec<u32> = (1..=8).collect();
        tokens_b.extend([101, 102, 103, 104, 105, 106, 107, 108]);
        let lease_b = cache.acquire_prefix(&tokens_b);
        assert_eq!(lease_b.matched_token_len, 8);
        assert_eq!(lease_b.block_table.as_slice(), &pages_a[..2]);
        assert!((cache.hit_rate() - 0.5).abs() < 1e-6);

        let mut working_b = lease_b.block_table.clone();
        for &p in &working_b {
            cache.slab().retain_page(p).unwrap();
        }
        let suffix_b = cache.alloc_pages_or_evict(2).unwrap();
        working_b.extend_from_slice(&suffix_b);

        let newly_cached = lease_b.finish_and_insert(&tokens_b, &working_b).unwrap();
        assert_eq!(newly_cached, 2);
        release_working_table(&cache, &working_b);

        assert_eq!(cache.cached_page_count(), 5);
        assert_eq!(cache.slab().free_page_count(), 16 - 5);
    }

    #[test]
    fn test_lru_eviction_respects_active_leases_and_pins() {
        let cache = make_test_cache(6);

        let tok_1 = vec![10, 11, 12, 13, 14, 15, 16, 17];
        let p1 = cache.alloc_pages_or_evict(2).unwrap();
        cache.insert(&tok_1, &p1).unwrap();
        release_working_table(&cache, &p1);

        let tok_2 = vec![20, 21, 22, 23, 24, 25, 26, 27];
        let p2 = cache.alloc_pages_or_evict(2).unwrap();
        cache.insert(&tok_2, &p2).unwrap();
        release_working_table(&cache, &p2);
        let active_lease = cache.acquire_prefix(&tok_2);

        let tok_3 = vec![30, 31, 32, 33, 34, 35, 36, 37];
        let p3 = cache.alloc_pages_or_evict(2).unwrap();
        cache.insert(&tok_3, &p3).unwrap();
        release_working_table(&cache, &p3);
        assert_eq!(cache.slab().free_page_count(), 0);

        cache.pin_prefix(&tok_1).unwrap();
        let new_alloc = cache.alloc_pages_or_evict(2).unwrap();
        assert_eq!(new_alloc.len(), 2);

        assert_eq!(cache.acquire_prefix(&tok_1).matched_token_len, 8);
        assert_eq!(cache.acquire_prefix(&tok_2).matched_token_len, 8);
        assert_eq!(cache.acquire_prefix(&tok_3).matched_token_len, 0);

        cache.unpin_prefix(&tok_1).unwrap();
        drop(active_lease);
    }

    #[test]
    fn test_warden_compaction_remaps_radix_edges_atomically() {
        let cache = make_test_cache(8);
        let scratch = cache.alloc_pages_or_evict(2).unwrap();
        let prompt = vec![42, 43, 44, 45, 46, 47, 48, 49];
        let cached_pages = cache.alloc_pages_or_evict(2).unwrap();
        assert_eq!(cached_pages.as_slice(), &[PageId(2), PageId(3)]);
        cache.insert(&prompt, &cached_pages).unwrap();
        release_working_table(&cache, &cached_pages);
        release_working_table(&cache, &scratch);

        let moves = cache.compact_and_remap(4);
        assert_eq!(moves.len(), 2);

        let lease = cache.acquire_prefix(&prompt);
        assert_eq!(lease.matched_token_len, 8);
        let mut sorted = lease.block_table.to_vec();
        sorted.sort();
        assert_eq!(sorted, vec![PageId(0), PageId(1)]);
    }
}
