use ahash::{AHashMap, AHasher};
use dreadnought_core::{PageId, Result};
use dreadnought_radix::RadixCache;
use parking_lot::Mutex;
use std::hash::{Hash, Hasher};
use std::sync::Arc;
use tokio_util::sync::CancellationToken;

/// Candidate high-frequency Engram memory prefix (e.g. core persona preamble + top Qdrant lore/context).
#[derive(Clone, Debug)]
pub struct HotEngramPrefix {
    pub engram_id: String,
    pub tokens: Vec<u32>,
    pub access_frequency: u64,
}

/// Pluggable provider returning the top-K highest-frequency Engram prefixes observed by Archive-AI / Qdrant.
pub trait EngramPrefixSource: Send + Sync {
    fn top_hot_prefixes(&self, limit: usize) -> Vec<HotEngramPrefix>;
}

/// Hardware/Runner callback (`DualModelPrefixKvPopulator`) that computes KV projections for newly allocated
/// suffix pages `[matched_token_len .. aligned_len]` before committing them into `RadixCache`.
pub trait PrefixKvPopulator: Send + Sync {
    fn populate_prefix_kv(
        &self,
        full_aligned_tokens: &[u32],
        cached_prefix_len: usize,
        full_block_table: &[PageId],
        cancel: &CancellationToken,
    ) -> Result<()>;
}

/// No-op KV populator for structural/metadata unit tests.
pub struct NoopKvPopulator;

impl PrefixKvPopulator for NoopKvPopulator {
    fn populate_prefix_kv(
        &self,
        _full_aligned_tokens: &[u32],
        _cached_prefix_len: usize,
        _full_block_table: &[PageId],
        cancel: &CancellationToken,
    ) -> Result<()> {
        if cancel.is_cancelled() {
            return Ok(());
        }
        Ok(())
    }
}

/// Object-safe Stage 1b hook invoked by `IdleWarden` during the 180-second maintenance cycle.
pub trait IdlePrefixWarmer: Send + Sync {
    /// Unpins displaced prefixes, pre-warms uncached top-K Engrams into `radix`, and pins them.
    /// Returns `(newly_warmed_pages, active_pinned_prefixes)`.
    fn warm_and_pin(
        &self,
        radix: &RadixCache,
        top_k: usize,
        max_pinned_page_budget: usize,
        cancel: &CancellationToken,
    ) -> Result<(usize, usize)>;
}

/// Stateful Stage 1b Engram manager reconciling live top-K Qdrant/Engram prefixes against `RadixCache`.
pub struct EngramWarmManager<S: EngramPrefixSource, P: PrefixKvPopulator = NoopKvPopulator> {
    source: Arc<S>,
    populator: Arc<P>,
    currently_pinned: Mutex<AHashMap<u64, Vec<u32>>>,
}

impl<S: EngramPrefixSource, P: PrefixKvPopulator> EngramWarmManager<S, P> {
    pub fn new(source: Arc<S>, populator: Arc<P>) -> Self {
        Self {
            source,
            populator,
            currently_pinned: Mutex::new(AHashMap::new()),
        }
    }

    pub fn pinned_engram_count(&self) -> usize {
        self.currently_pinned.lock().len()
    }
}

impl<S: EngramPrefixSource + 'static, P: PrefixKvPopulator + 'static> IdlePrefixWarmer
    for EngramWarmManager<S, P>
{
    fn warm_and_pin(
        &self,
        radix: &RadixCache,
        top_k: usize,
        max_pinned_page_budget: usize,
        cancel: &CancellationToken,
    ) -> Result<(usize, usize)> {
        if top_k == 0 || max_pinned_page_budget == 0 || cancel.is_cancelled() {
            return Ok((0, self.pinned_engram_count()));
        }
        let tpp = radix.slab().geometry().tokens_per_page;
        let mut candidates = self.source.top_hot_prefixes(top_k);
        candidates.sort_by(|a, b| b.access_frequency.cmp(&a.access_frequency));

        let mut selected: Vec<(u64, Vec<u32>)> = Vec::with_capacity(candidates.len());
        let mut budget_used_pages = 0usize;
        for cand in candidates {
            let aligned_len = (cand.tokens.len() / tpp) * tpp;
            if aligned_len == 0 {
                continue;
            }
            let pages_needed = aligned_len / tpp;
            if budget_used_pages + pages_needed > max_pinned_page_budget {
                continue;
            }
            budget_used_pages += pages_needed;
            let aligned_tokens = cand.tokens[..aligned_len].to_vec();
            selected.push((hash_tokens(&aligned_tokens), aligned_tokens));
        }

        let next_hashes: ahash::AHashSet<u64> = selected.iter().map(|(h, _)| *h).collect();

        // 1. Demote & unpin any previously pinned Engrams that dropped out of the top-K set
        {
            let mut pinned_map = self.currently_pinned.lock();
            let stale_keys: Vec<u64> = pinned_map
                .keys()
                .copied()
                .filter(|h| !next_hashes.contains(h))
                .collect();
            for k in stale_keys {
                if let Some(old_tokens) = pinned_map.remove(&k) {
                    let _ = radix.unpin_prefix(&old_tokens);
                }
            }
        }

        // 2. Incrementally pre-warm missing suffix pages & pin all active top-K Engrams
        let mut newly_warmed_pages = 0usize;
        for (hash, aligned_tokens) in selected {
            if cancel.is_cancelled() {
                break;
            }
            let total_pages = aligned_tokens.len() / tpp;
            if !radix.is_fully_cached(&aligned_tokens) {
                let lease = radix.acquire_prefix(&aligned_tokens);
                let matched_pages = lease.matched_token_len / tpp;
                let missing_pages = total_pages.saturating_sub(matched_pages);

                let mut working_table = lease.block_table.clone();
                for &p in &working_table {
                    radix.slab().retain_page(p)?;
                }
                let alloc_res = radix.alloc_pages_or_evict(missing_pages);
                let suffix_pages = match alloc_res {
                    Ok(p) => p,
                    Err(e) => {
                        for &p in &working_table {
                            let _ = radix.slab().release_page(p);
                        }
                        return Err(e);
                    }
                };
                working_table.extend_from_slice(&suffix_pages);

                let pop_res = self.populator.populate_prefix_kv(
                    &aligned_tokens,
                    lease.matched_token_len,
                    &working_table,
                    cancel,
                );
                if cancel.is_cancelled() || pop_res.is_err() {
                    drop(lease);
                    for p in working_table {
                        let _ = radix.slab().release_page(p);
                    }
                    pop_res?;
                    break;
                }

                let inserted = lease.finish_and_insert(&aligned_tokens, &working_table)?;
                newly_warmed_pages += inserted;
                for p in working_table {
                    radix.slab().release_page(p)?;
                }
            }

            // Re-assert pin along the entire root-to-leaf chain
            radix.pin_prefix(&aligned_tokens)?;
            self.currently_pinned.lock().insert(hash, aligned_tokens);
        }

        let active_count = self.pinned_engram_count();
        Ok((newly_warmed_pages, active_count))
    }
}

#[inline]
fn hash_tokens(tokens: &[u32]) -> u64 {
    let mut hasher = AHasher::default();
    tokens.hash(&mut hasher);
    hasher.finish()
}
