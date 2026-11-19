use crate::tree::{DraftTree, MAX_TREE_NODES};

#[derive(Clone, Debug)]
pub struct PackedSeqSlice {
    pub seq_id: u64,
    pub token_offset: u32,
    pub num_nodes: u32,
    /// Prefix KV length BEFORE the root token of this draft tree.
    pub prefix_kv_len: u32,
}

/// Flattened multi-sequence tree-verification tensor layout for a single Target GPU pass.
#[derive(Clone, Debug, Default)]
pub struct PackedTreeBatch {
    /// Flattened candidate token IDs across all trees in the decode batch.
    pub packed_tokens: Vec<u32>,
    /// Depth-correct RoPE positions (`prefix_kv_len + node.depth`). Sibling branches share
    /// identical RoPE positions.
    pub packed_positions: Vec<u32>,
    /// Per-node 64-bit ancestor bitmask: bit `j` == 1 iff node `j` (within the same sequence's
    /// local tree `0..num_nodes`) is visible to node `i`.
    pub causal_ancestor_mask: Vec<u64>,
    /// Ragged cumulative node offsets `[0, n0, n0 + n1, ...]` for CubeCL/FlashInfer tree kernels.
    pub tree_indptr: Vec<u32>,
    pub slices: Vec<PackedSeqSlice>,
}

impl PackedTreeBatch {
    pub fn with_capacity(max_seqs: usize) -> Self {
        let mut tree_indptr = Vec::with_capacity(max_seqs + 1);
        tree_indptr.push(0);
        Self {
            packed_tokens: Vec::with_capacity(max_seqs * 16),
            packed_positions: Vec::with_capacity(max_seqs * 16),
            causal_ancestor_mask: Vec::with_capacity(max_seqs * 16),
            tree_indptr,
            slices: Vec::with_capacity(max_seqs),
        }
    }

    pub fn clear(&mut self) {
        self.packed_tokens.clear();
        self.packed_positions.clear();
        self.causal_ancestor_mask.clear();
        self.tree_indptr.clear();
        self.tree_indptr.push(0);
        self.slices.clear();
    }

    /// Packs a sequence's `DraftTree` into the contiguous verification buffers in O(N) time,
    /// exploiting topological parent-before-child ordering (`mask[i] = mask[parent] | (1 << i)`).
    pub fn append_tree(&mut self, seq_id: u64, prefix_kv_len: u32, tree: &DraftTree) {
        assert!(
            tree.len() <= MAX_TREE_NODES,
            "DraftTree exceeds 64-bit causal mask limit ({})",
            tree.len()
        );
        let token_offset = self.packed_tokens.len() as u32;
        let mask_base = self.causal_ancestor_mask.len();
        for (local_idx, node) in tree.nodes.iter().enumerate() {
            self.packed_tokens.push(node.token_id);
            self.packed_positions
                .push(prefix_kv_len + (node.depth as u32));
            let self_bit = 1u64 << local_idx;
            let mask = match node.parent_idx {
                None => self_bit,
                Some(p_idx) => {
                    debug_assert!(
                        (p_idx as usize) < local_idx,
                        "DraftTree must be topologically ordered"
                    );
                    self.causal_ancestor_mask[mask_base + (p_idx as usize)] | self_bit
                }
            };
            self.causal_ancestor_mask.push(mask);
        }
        let num_nodes = tree.len() as u32;
        self.tree_indptr.push(self.packed_tokens.len() as u32);
        self.slices.push(PackedSeqSlice {
            seq_id,
            token_offset,
            num_nodes,
            prefix_kv_len,
        });
    }

    /// Expands sequence `slice_idx`'s 64-bit masks into a dense `[num_nodes * num_nodes]` boolean
    /// matrix (handy for CPU unit tests and reference attention validation).
    pub fn dense_local_mask(&self, slice_idx: usize) -> Vec<bool> {
        let s = &self.slices[slice_idx];
        let n = s.num_nodes as usize;
        let base = s.token_offset as usize;
        let mut dense = vec![false; n * n];
        for i in 0..n {
            let row_bits = self.causal_ancestor_mask[base + i];
            for j in 0..n {
                dense[i * n + j] = ((row_bits >> j) & 1) == 1;
            }
        }
        dense
    }
}
