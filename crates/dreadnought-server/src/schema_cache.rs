use ahash::{AHashMap, AHasher};
use dreadnought_core::TokenizerCodec;
use dreadnought_sched::{compile_json_schema_to_fsm, CompressedFsm, SchemaCompileError};
use parking_lot::RwLock;
use serde_json::Value;
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

struct CachedSchemaEntry {
    canonical_json: String,
    fsm: Arc<CompressedFsm>,
    last_used_tick: u64,
}

/// Thread-safe `AHashMap` cache of compiled `CompressedFsm` grammars keyed by canonical JSON Schema hash.
pub struct SchemaFsmCache {
    entries: RwLock<AHashMap<u64, CachedSchemaEntry>>,
    max_entries: usize,
    clock: AtomicU64,
    pub cache_hits: AtomicU64,
    pub cache_misses: AtomicU64,
}

impl SchemaFsmCache {
    pub fn new(max_entries: usize) -> Self {
        let cap = max_entries.max(16);
        Self {
            entries: RwLock::new(AHashMap::with_capacity(cap)),
            max_entries: cap,
            clock: AtomicU64::new(1),
            cache_hits: AtomicU64::new(0),
            cache_misses: AtomicU64::new(0),
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.entries.read().len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub fn hit_count(&self) -> u64 {
        self.cache_hits.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn miss_count(&self) -> u64 {
        self.cache_misses.load(Ordering::Relaxed)
    }

    /// Resolves `schema` to a compiled `Arc<CompressedFsm>` in ~5 ns on cache hit, or compiles
    /// outside the write lock on first encounter and caches it for all future agent requests.
    pub fn get_or_compile(
        &self,
        schema: &Value,
        codec: &dyn TokenizerCodec,
    ) -> Result<Arc<CompressedFsm>, SchemaCompileError> {
        let canonical =
            serde_json::to_string(schema).map_err(|_| SchemaCompileError::InvalidRoot)?;
        let key_hash = hash_canonical(&canonical);
        let tick = self.clock.fetch_add(1, Ordering::Relaxed);

        {
            let guard = self.entries.read();
            if let Some(entry) = guard.get(&key_hash) {
                if entry.canonical_json == canonical {
                    self.cache_hits.fetch_add(1, Ordering::Relaxed);
                    return Ok(entry.fsm.clone());
                }
            }
        }

        self.cache_misses.fetch_add(1, Ordering::Relaxed);
        let compiled = compile_json_schema_to_fsm(schema, codec)?;

        {
            let mut guard = self.entries.write();
            if let Some(existing) = guard.get_mut(&key_hash) {
                if existing.canonical_json == canonical {
                    existing.last_used_tick = tick;
                    return Ok(existing.fsm.clone());
                }
            }
            if guard.len() >= self.max_entries {
                if let Some((&oldest_key, _)) = guard
                    .iter()
                    .min_by_key(|(_, entry)| entry.last_used_tick)
                {
                    guard.remove(&oldest_key);
                }
            }
            guard.insert(
                key_hash,
                CachedSchemaEntry {
                    canonical_json: canonical,
                    fsm: compiled.clone(),
                    last_used_tick: tick,
                },
            );
        }
        Ok(compiled)
    }
}

#[inline]
fn hash_canonical(s: &str) -> u64 {
    let mut hasher = AHasher::default();
    s.hash(&mut hasher);
    hasher.finish()
}
