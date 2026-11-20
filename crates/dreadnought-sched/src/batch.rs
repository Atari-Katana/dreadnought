use crate::request::SeqId;
use dreadnought_core::PageId;
use smallvec::SmallVec;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScheduledKind {
    PrefillChunk { is_last_chunk: bool },
    DecodeStep,
}

#[derive(Clone, Debug)]
pub struct SequenceSliceMeta {
    pub seq_id: SeqId,
    pub kind: ScheduledKind,
    /// Offset and token count inside `BatchPlan::input_tokens`.
    pub token_offset: u32,
    pub num_tokens: u32,
    /// Total sequence context length (cached + current chunk) visible to PagedAttention.
    pub seq_kv_len: u32,
    /// Offset and page count inside `BatchPlan::flat_page_table`.
    pub page_table_offset: u32,
    pub page_table_len: u32,
    /// Row index inside `BatchPlan::vocab_bitmask_words` (`None` if unconstrained).
    pub bitmask_row: Option<u32>,
    /// Whether the GPU kernel should emit a sampled next token for the final token of this slice.
    pub emits_sample: bool,
    pub temperature: f32,
}

/// Flattened ragged-tensor descriptor ready for asynchronous H2D DMA transfer (`cuMemcpyHtoDAsync`).
#[derive(Debug, Default)]
pub struct BatchPlan {
    pub step_id: u64,
    /// Packed ragged input tokens across all scheduled decode & prefill-chunk sequences.
    pub input_tokens: Vec<u32>,
    /// RoPE absolute token positions matching `input_tokens` 1:1.
    pub positions: Vec<u32>,
    /// Physical KV write slot (`page_id * tokens_per_page + page_offset`) for every token in `input_tokens`.
    pub out_cache_loc: Vec<u32>,
    /// Flattened block tables concatenated across all scheduled sequences.
    pub flat_page_table: Vec<PageId>,
    /// Cumulative token offsets (`[0, n0, n0+n1, ...]`) for FlashInfer / CubeCL ragged prefill kernels.
    pub qo_indptr: Vec<u32>,
    /// Cumulative page-table offsets (`[0, p0, p0+p1, ...]`).
    pub kv_page_indptr: Vec<u32>,
    /// Contiguous `[num_constrained_seqs * words_per_vocab]` bitmask matrix for fused GPU logit masking.
    pub vocab_bitmask_words: Vec<u32>,
    pub bitmask_stride_words: usize,
    pub sequences: Vec<SequenceSliceMeta>,
}

impl BatchPlan {
    pub fn with_capacity(max_seqs: usize, max_batch_tokens: usize, vocab_words: usize) -> Self {
        Self {
            step_id: 0,
            input_tokens: Vec::with_capacity(max_batch_tokens),
            positions: Vec::with_capacity(max_batch_tokens),
            out_cache_loc: Vec::with_capacity(max_batch_tokens),
            flat_page_table: Vec::with_capacity(max_seqs * 64),
            qo_indptr: Vec::with_capacity(max_seqs + 1),
            kv_page_indptr: Vec::with_capacity(max_seqs + 1),
            vocab_bitmask_words: Vec::with_capacity(max_seqs * vocab_words),
            bitmask_stride_words: vocab_words,
            sequences: Vec::with_capacity(max_seqs),
        }
    }

    /// Resets lengths to zero while retaining all underlying buffer capacities.
    pub fn clear_reuse(&mut self, step_id: u64, vocab_words: usize) {
        self.step_id = step_id;
        self.input_tokens.clear();
        self.positions.clear();
        self.out_cache_loc.clear();
        self.flat_page_table.clear();
        self.qo_indptr.clear();
        self.qo_indptr.push(0);
        self.kv_page_indptr.clear();
        self.kv_page_indptr.push(0);
        self.vocab_bitmask_words.clear();
        self.bitmask_stride_words = vocab_words;
        self.sequences.clear();
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.sequences.is_empty()
    }
}

/// GPU output returned per `emits_sample == true` sequence after forward + rejection/categorical sample.
/// Supports both single-token decode (`extra_tokens` empty) and multi-token speculative emission
/// (`token_id` followed by `extra_tokens`, where `extra_tokens.len()` accepted draft tokens were
/// already verified and committed into the target's KV/SSM state).
#[derive(Clone, Debug)]
pub struct SampledToken {
    pub seq_id: SeqId,
    pub token_id: u32,
    pub extra_tokens: SmallVec<[u32; 7]>,
}

impl SampledToken {
    #[inline]
    pub fn single(seq_id: SeqId, token_id: u32) -> Self {
        Self {
            seq_id,
            token_id,
            extra_tokens: SmallVec::new(),
        }
    }

    #[inline]
    pub fn from_emitted(seq_id: SeqId, emitted: &[u32]) -> Option<Self> {
        let (&first, rest) = emitted.split_first()?;
        Some(Self {
            seq_id,
            token_id: first,
            extra_tokens: SmallVec::from_slice(rest),
        })
    }

    #[inline]
    pub fn iter_tokens(&self) -> impl Iterator<Item = u32> + '_ {
        std::iter::once(self.token_id).chain(self.extra_tokens.iter().copied())
    }
}

#[derive(Clone, Debug, Default)]
pub struct BatchOutput {
    pub step_id: u64,
    pub sampled: Vec<SampledToken>,
}
