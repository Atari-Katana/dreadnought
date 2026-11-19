use ahash::AHashMap;
use dreadnought_core::PageId;
use smallvec::SmallVec;

/// Strongly-typed index into the RadixTree slab arena.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct NodeId(pub u32);

impl NodeId {
    pub const ROOT: Self = Self(0);
}

/// Stack-optimized token slice (up to 64 tokens = 4 pages inline before spilling to heap).
pub type TokenEdge = SmallVec<[u32; 64]>;

/// Stack-optimized page slice matching `TokenEdge` (up to 8 pages = 128 tokens inline).
pub type PageEdge = SmallVec<[PageId; 8]>;

#[derive(Debug)]
pub struct RadixNode {
    pub id: NodeId,
    pub parent: Option<NodeId>,
    /// Compressed token sequence along the incoming edge from `parent -> self`. Empty for ROOT.
    pub edge_tokens: TokenEdge,
    /// Physical KV pages corresponding 1:1 with `edge_tokens.chunks_exact(tokens_per_page)`.
    pub edge_pages: PageEdge,
    /// Child map keyed by the first token (`edge_tokens[0]`) of each outgoing child edge.
    pub children: AHashMap<u32, NodeId>,
    /// Active inflight requests currently reading/extending through this node.
    /// Any node with `lock_ref > 0` or `pinned == true` is immune to LRU eviction.
    pub lock_ref: u32,
    /// Monotonic logical clock updated on every prefix hit or insertion.
    pub last_access_tick: u64,
    /// Cumulative hit counter used by the 180-second Warden to auto-pin hot system prompts.
    pub hit_count: u64,
    /// Warden-pinned system prompt node (immune to eviction).
    pub pinned: bool,
}

impl RadixNode {
    pub fn new_root() -> Self {
        Self {
            id: NodeId::ROOT,
            parent: None,
            edge_tokens: TokenEdge::new(),
            edge_pages: PageEdge::new(),
            children: AHashMap::new(),
            lock_ref: 1, // Root is permanently locked
            last_access_tick: u64::MAX,
            hit_count: 0,
            pinned: true,
        }
    }

    pub fn new_child(
        id: NodeId,
        parent: NodeId,
        edge_tokens: TokenEdge,
        edge_pages: PageEdge,
        tick: u64,
    ) -> Self {
        Self {
            id,
            parent: Some(parent),
            edge_tokens,
            edge_pages,
            children: AHashMap::new(),
            lock_ref: 0,
            last_access_tick: tick,
            hit_count: 1,
            pinned: false,
        }
    }

    #[inline]
    pub fn is_evictable_leaf(&self) -> bool {
        self.id != NodeId::ROOT && self.children.is_empty() && self.lock_ref == 0 && !self.pinned
    }
}
