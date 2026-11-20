use crate::error::{KernelError, KernelResult};
use crate::quant_matmul::quantized_linear_f32;
use crate::transformer::{
    commit_accepted_tree_kv_to_slab, forward_transformer_layer_f32, rmsnorm_hidden_f32,
    LayerBatchTopology, LayerScratch, TransformerArchConfig, TransformerLayerBindings,
};
use crate::weights::{DeviceTensorBinding, WeightArena};
use ahash::AHashMap;
use dreadnought_core::{
    BlockTable, DreadnoughtError, KvSlabAllocator, MappedWeights, MetadataValue, PageId,
};
use dreadnought_speculate::{DraftModelRunner, PackedTreeBatch, TargetTreeRunner};
use dreadnought_warden::PrefixKvPopulator;
use parking_lot::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

/// Complete model-level bindings across GGUF and HuggingFace Safetensors,
/// including automatic tied-embedding detection.
pub struct ModelWeights {
    pub arena: Arc<WeightArena>,
    pub token_embd: DeviceTensorBinding,
    pub layers: Vec<TransformerLayerBindings>,
    pub output_norm: DeviceTensorBinding,
    pub lm_head: DeviceTensorBinding,
    pub tied_embeddings: bool,
    pub vocab_size: usize,
}

impl ModelWeights {
    pub fn from_arena(arena: Arc<WeightArena>, num_layers: usize) -> KernelResult<Self> {
        let token_embd = arena
            .get("token_embd.weight")
            .or_else(|_| arena.get("model.embed_tokens.weight"))?
            .clone();
        if token_embd.shape.0.len() != 2 {
            return Err(KernelError::InvalidDimension(
                "token_embd.weight must be 2D [vocab_size, hidden_size]",
            ));
        }
        let vocab_size = token_embd.shape.0[0];
        let mut layers = Vec::with_capacity(num_layers);
        for l in 0..num_layers {
            layers.push(TransformerLayerBindings::from_arena(&arena, l)?);
        }
        let output_norm = arena
            .get("output_norm.weight")
            .or_else(|_| arena.get("model.norm.weight"))?
            .clone();
        let (lm_head, tied_embeddings) = match arena
            .get("output.weight")
            .or_else(|_| arena.get("lm_head.weight"))
        {
            Ok(head) => (head.clone(), false),
            Err(_) => (token_embd.clone(), true),
        };
        Ok(Self {
            arena,
            token_embd,
            layers,
            output_norm,
            lm_head,
            tied_embeddings,
            vocab_size,
        })
    }
}

/// Extracts `general.architecture` from GGUF KV metadata, if present.
pub fn detect_gguf_architecture(mapped: &MappedWeights) -> Option<&str> {
    match mapped.metadata().get("general.architecture") {
        Some(MetadataValue::String(s)) => Some(s.as_str()),
        _ => None,
    }
}

/// Validates that the GGUF architecture is genuinely supported by `LlamaQwenModelRunner`
/// and extracts its `TransformerArchConfig`. Never mislabels hybrid architectures
/// (such as `qwen35` Gated DeltaNet) as Llama or Qwen2.
pub fn validate_supported_gguf_architecture(
    mapped: &MappedWeights,
    tokens_per_page: usize,
) -> KernelResult<TransformerArchConfig> {
    if let Some(arch) = detect_gguf_architecture(mapped) {
        let lower = arch.to_ascii_lowercase();
        if lower.starts_with("qwen35") || lower.starts_with("qwen3_5") {
            return Err(KernelError::Core(DreadnoughtError::WeightFormat {
                format: "GGUF",
                reason: format!(
                    "architecture '{arch}' requires hybrid Gated DeltaNet linear-attention + full-attention layers, which are not yet implemented in LlamaQwenModelRunner"
                ),
            }));
        }
        if lower != "llama" && lower != "qwen2" && lower != "qwen3" {
            return Err(KernelError::Core(DreadnoughtError::WeightFormat {
                format: "GGUF",
                reason: format!(
                    "unsupported GGUF architecture '{arch}'; supported dense architectures: llama, qwen2, qwen3"
                ),
            }));
        }
    }
    arch_config_from_gguf_metadata(mapped, tokens_per_page).ok_or_else(|| {
        KernelError::Core(DreadnoughtError::WeightFormat {
            format: "GGUF",
            reason: "missing required transformer dimension metadata (embedding_length, feed_forward_length, block_count, attention.head_count)".into(),
        })
    })
}

/// Auto-extracts `TransformerArchConfig` directly from GGUF KV metadata (`llama.*` or `qwen2.*`).
pub fn arch_config_from_gguf_metadata(
    mapped: &MappedWeights,
    tokens_per_page: usize,
) -> Option<TransformerArchConfig> {
    let meta = mapped.metadata();
    let get_usize = |k1: &str, k2: &str| -> Option<usize> {
        match meta.get(k1).or_else(|| meta.get(k2))? {
            MetadataValue::UInt32(v) => Some(*v as usize),
            MetadataValue::UInt64(v) => Some(*v as usize),
            MetadataValue::Int32(v) => Some(*v as usize),
            _ => None,
        }
    };
    let get_f32 = |k1: &str, k2: &str, default: f32| -> f32 {
        match meta.get(k1).or_else(|| meta.get(k2)) {
            Some(MetadataValue::Float32(v)) => *v,
            Some(MetadataValue::Float64(v)) => *v as f32,
            _ => default,
        }
    };

    let hidden_size = get_usize("llama.embedding_length", "qwen2.embedding_length")?;
    let intermediate_size = get_usize("llama.feed_forward_length", "qwen2.feed_forward_length")?;
    let num_layers = get_usize("llama.block_count", "qwen2.block_count")?;
    let num_q_heads = get_usize("llama.attention.head_count", "qwen2.attention.head_count")?;
    let num_kv_heads =
        get_usize("llama.attention.head_count_kv", "qwen2.attention.head_count_kv")
            .unwrap_or(num_q_heads);
    let head_dim = hidden_size / num_q_heads;
    let rms_norm_eps = get_f32(
        "llama.attention.layer_norm_rms_epsilon",
        "qwen2.attention.layer_norm_rms_epsilon",
        1e-5,
    );
    let rope_theta = get_f32("llama.rope.freq_base", "qwen2.rope.freq_base", 500_000.0);

    Some(TransformerArchConfig {
        hidden_size,
        intermediate_size,
        num_layers,
        num_q_heads,
        num_kv_heads,
        head_dim,
        rms_norm_eps,
        rope_theta,
        tokens_per_page,
    })
}

/// Dequantizes ONLY the requested `token_ids` rows from `token_embd` (`F32`, `F16`, `Q8_0`, `Q4KM`, `Q6K`).
pub fn gather_token_embeddings_f32(
    token_embd: &DeviceTensorBinding,
    token_ids: &[u32],
    hidden_size: usize,
    out_hidden: &mut [f32],
) -> KernelResult<()> {
    let vocab_size = token_embd.shape.0[0];
    if token_embd.shape.0[1] != hidden_size || out_hidden.len() != token_ids.len() * hidden_size {
        return Err(KernelError::InvalidDimension(
            "Embedding gather shape mismatch",
        ));
    }
    let raw_table: &[u8] = unsafe {
        std::slice::from_raw_parts(
            token_embd.view.device_ptr as *const u8,
            token_embd.view.byte_len,
        )
    };
    for (row_idx, &tok_u32) in token_ids.iter().enumerate() {
        let tok = tok_u32 as usize;
        if tok >= vocab_size {
            return Err(KernelError::InvalidDimension("Token ID >= vocab_size"));
        }
        let dst = &mut out_hidden[row_idx * hidden_size..(row_idx + 1) * hidden_size];
        let row_bytes = token_embd
            .view
            .dtype
            .storage_bytes_for_numel(hidden_size)
            .ok_or(KernelError::InvalidDimension(
                "Unsupported DType or misaligned hidden_size for token_embd.weight",
            ))?;
        let src_row = &raw_table[tok * row_bytes..(tok + 1) * row_bytes];
        crate::ggml_quants::dequantize_row_to_f32(token_embd.view.dtype, src_row, dst)?;
    }
    Ok(())
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum LogitsMode {
    None,
    LastTokenOnly,
    AllTokens,
}

pub(crate) enum KvWriteMode<'a> {
    SnapshotToPendingTree,
    DirectCommit {
        page_slice: &'a [PageId],
        prefix_kv_len: usize,
        accepted: &'a [u16],
    },
}

struct PendingTreeBatchCache {
    seq_offsets: AHashMap<u64, (usize, usize)>,
    layer_tree_kv: Vec<(Vec<f32>, Vec<f32>)>,
}

struct RunnerMutableState {
    layer_kv_slabs: Vec<Vec<f32>>,
    seq_tables: AHashMap<u64, BlockTable>,
    seq_verified_len: AHashMap<u64, u32>,
    scratch: LayerScratch,
    hidden_buf: Vec<f32>,
    final_norm_buf: Vec<f32>,
    logits_buf: Vec<f32>,
    pending_tree: PendingTreeBatchCache,
    flat_page_table: Vec<PageId>,
    page_indptr: Vec<u32>,
    prefix_lens: Vec<u32>,
    #[cfg(feature = "cuda")]
    cuda: Option<crate::cuda_runner::CudaTransformerState>,
}

/// Complete N-Layer Llama-3 / Qwen-2.5 Model Runner implementing BOTH
/// `TargetTreeRunner` and `DraftModelRunner`.
pub struct LlamaQwenModelRunner {
    cfg: TransformerArchConfig,
    weights: ModelWeights,
    slab_allocator: Arc<KvSlabAllocator>,
    state: Mutex<RunnerMutableState>,
}

impl LlamaQwenModelRunner {
    pub fn new(
        cfg: TransformerArchConfig,
        weights: ModelWeights,
        slab_allocator: Arc<KvSlabAllocator>,
        max_batch_tokens: usize,
    ) -> KernelResult<Self> {
        cfg.validate()?;
        let cap = max_batch_tokens.max(64);
        let num_pages = slab_allocator.geometry().num_pages;
        let kv_dim = cfg.num_kv_heads * cfg.head_dim;
        let single_layer_slab_elems = num_pages * 2 * cfg.tokens_per_page * kv_dim;
        let layer_kv_slabs = (0..cfg.num_layers)
            .map(|_| vec![0.0f32; single_layer_slab_elems])
            .collect();
        let layer_tree_kv = (0..cfg.num_layers)
            .map(|_| (vec![0.0f32; cap * kv_dim], vec![0.0f32; cap * kv_dim]))
            .collect();
        let vocab_size = weights.vocab_size;

        Ok(Self {
            state: Mutex::new(RunnerMutableState {
                layer_kv_slabs,
                seq_tables: AHashMap::with_capacity(64),
                seq_verified_len: AHashMap::with_capacity(64),
                scratch: LayerScratch::with_capacity(cap, &cfg),
                hidden_buf: vec![0.0f32; cap * cfg.hidden_size],
                final_norm_buf: vec![0.0f32; cap * cfg.hidden_size],
                logits_buf: vec![0.0f32; cap * vocab_size],
                pending_tree: PendingTreeBatchCache {
                    seq_offsets: AHashMap::with_capacity(64),
                    layer_tree_kv,
                },
                flat_page_table: Vec::with_capacity(256),
                page_indptr: Vec::with_capacity(65),
                prefix_lens: Vec::with_capacity(64),
                #[cfg(feature = "cuda")]
                cuda: None,
            }),
            cfg,
            weights,
            slab_allocator,
        })
    }

    /// Constructs a 100% GPU-resident CUDA runner executing all transformer layers, KV slabs,
    /// RoPE, Paged Tree Attention, SwiGLU, and quantized matmuls (`Q4_K`/`Q6_K`/`Q8_0`/`F16`/`F32`)
    /// directly on the target NVIDIA GPU via NVRTC PTX kernels.
    #[cfg(feature = "cuda")]
    pub fn new_cuda(
        device: Arc<cudarc::driver::CudaDevice>,
        cfg: TransformerArchConfig,
        weights: ModelWeights,
        slab_allocator: Arc<KvSlabAllocator>,
        max_batch_tokens: usize,
    ) -> KernelResult<Self> {
        cfg.validate()?;
        if !weights.arena.is_cuda_resident() {
            return Err(KernelError::InvalidDimension(
                "LlamaQwenModelRunner::new_cuda requires a CUDA-resident WeightArena",
            ));
        }
        let cap = max_batch_tokens.max(64);
        let num_pages = slab_allocator.geometry().num_pages;
        let vocab_size = weights.vocab_size;
        let cuda_state = crate::cuda_runner::CudaTransformerState::new(
            device,
            &cfg,
            vocab_size,
            num_pages,
            cap,
        )?;
        Ok(Self {
            state: Mutex::new(RunnerMutableState {
                layer_kv_slabs: Vec::new(),
                seq_tables: AHashMap::with_capacity(64),
                seq_verified_len: AHashMap::with_capacity(64),
                scratch: LayerScratch::with_capacity(1, &cfg),
                hidden_buf: Vec::new(),
                final_norm_buf: Vec::new(),
                logits_buf: vec![0.0f32; cap * vocab_size],
                pending_tree: PendingTreeBatchCache {
                    seq_offsets: AHashMap::with_capacity(64),
                    layer_tree_kv: Vec::new(),
                },
                flat_page_table: Vec::with_capacity(256),
                page_indptr: Vec::with_capacity(65),
                prefix_lens: Vec::with_capacity(64),
                cuda: Some(cuda_state),
            }),
            cfg,
            weights,
            slab_allocator,
        })
    }

    #[inline]
    pub fn arch_config(&self) -> &TransformerArchConfig {
        &self.cfg
    }

    #[inline]
    pub fn vocab_size(&self) -> usize {
        self.weights.vocab_size
    }

    #[inline]
    pub fn has_tied_embeddings(&self) -> bool {
        self.weights.tied_embeddings
    }

    pub fn bind_sequence_pages(&self, seq_id: u64, table: BlockTable, verified_kv_len: u32) {
        let mut st = self.state.lock();
        st.seq_tables.insert(seq_id, table);
        st.seq_verified_len.insert(seq_id, verified_kv_len);
    }

    /// Detaches `seq_id`'s `BlockTable` metadata from the runner WITHOUT decrementing
    /// `KvSlabAllocator` reference counts (used when `RadixCache` retains ownership of warmed pages).
    pub fn unbind_sequence_without_release(&self, seq_id: u64) {
        let mut st = self.state.lock();
        st.seq_verified_len.remove(&seq_id);
        st.seq_tables.remove(&seq_id);
    }

    pub fn release_sequence(&self, seq_id: u64) -> dreadnought_core::Result<()> {
        let mut st = self.state.lock();
        st.seq_verified_len.remove(&seq_id);
        if let Some(table) = st.seq_tables.remove(&seq_id) {
            for page in table {
                self.slab_allocator.release_page(page)?;
            }
        }
        Ok(())
    }

    /// Prefills `prompt_tokens` at `start_pos` for `seq_id`, writing all K/V projections across all
    /// `num_layers` into `seq_tables[seq_id]` and returning the final token's `[vocab_size]` logits.
    pub fn prefill_sequence(
        &self,
        seq_id: u64,
        prompt_tokens: &[u32],
        start_pos: u32,
    ) -> dreadnought_core::Result<Vec<f32>> {
        if prompt_tokens.is_empty() {
            return Ok(vec![0.0f32; self.weights.vocab_size]);
        }
        let mut masks = [0u64; 64];
        let mut accepted = [0u16; 64];
        for i in 0..64 {
            masks[i] = if i == 63 { u64::MAX } else { (1u64 << (i + 1)) - 1 };
            accepted[i] = i as u16;
        }
        let mut positions = [0u32; 64];
        let mut last_logits = Vec::new();
        let mut cursor = 0usize;
        while cursor < prompt_tokens.len() {
            let chunk_len = (prompt_tokens.len() - cursor).min(64);
            let chunk = &prompt_tokens[cursor..cursor + chunk_len];
            let chunk_start_pos = start_pos + (cursor as u32);
            let is_last_chunk = cursor + chunk_len == prompt_tokens.len();
            for (i, pos_slot) in positions.iter_mut().enumerate().take(chunk_len) {
                *pos_slot = chunk_start_pos + (i as u32);
            }

            let mut st = self.state.lock();
            self.ensure_seq_capacity(&mut st, seq_id, (chunk_start_pos as usize) + chunk_len)?;
            let mut page_table = std::mem::take(&mut st.flat_page_table);
            page_table.clear();
            page_table.extend_from_slice(&st.seq_tables[&seq_id]);
            let page_indptr = [0u32, page_table.len() as u32];
            let prefix_lens = [chunk_start_pos];
            let tree_indptr = [0u32, chunk_len as u32];

            let fwd_res = self.forward_internal(
                &mut st,
                chunk,
                &LayerBatchTopology {
                    positions: &positions[..chunk_len],
                    page_table: &page_table,
                    page_indptr: &page_indptr,
                    prefix_lens: &prefix_lens,
                    tree_indptr: &tree_indptr,
                    causal_ancestor_mask: &masks[..chunk_len],
                },
                KvWriteMode::DirectCommit {
                    page_slice: &page_table,
                    prefix_kv_len: chunk_start_pos as usize,
                    accepted: &accepted[..chunk_len],
                },
                if is_last_chunk {
                    LogitsMode::LastTokenOnly
                } else {
                    LogitsMode::None
                },
            );
            st.flat_page_table = page_table;
            fwd_res?;

            let new_verified = chunk_start_pos + (chunk_len as u32);
            st.seq_verified_len.insert(seq_id, new_verified);
            if is_last_chunk {
                let v = self.weights.vocab_size;
                last_logits = st.logits_buf[..v].to_vec();
            }
            cursor += chunk_len;
        }
        Ok(last_logits)
    }

    /// Computes real multi-layer KV projections for `full_aligned_tokens[cached_prefix_len..]`
    /// directly into the caller-supplied `borrowed_pages` in preemptible `chunk_size` steps,
    /// skipping the final LM head projection.
    pub fn populate_borrowed_pages_preemptible(
        &self,
        maint_seq_id: u64,
        full_aligned_tokens: &[u32],
        cached_prefix_len: usize,
        borrowed_pages: &[PageId],
        chunk_size: usize,
        cancel: &tokio_util::sync::CancellationToken,
    ) -> dreadnought_core::Result<()> {
        if cached_prefix_len >= full_aligned_tokens.len() {
            return Ok(());
        }
        let step_cap = chunk_size.clamp(1, 64);
        let required_pages = full_aligned_tokens.len().div_ceil(self.cfg.tokens_per_page);
        if borrowed_pages.len() < required_pages {
            return Err(DreadnoughtError::ShapeMismatch {
                expected: vec![required_pages],
                actual: vec![borrowed_pages.len()],
            });
        }

        self.bind_sequence_pages(
            maint_seq_id,
            BlockTable::from_slice(&borrowed_pages[..required_pages]),
            cached_prefix_len as u32,
        );

        let result = (|| -> dreadnought_core::Result<()> {
            let mut masks = [0u64; 64];
            let mut accepted = [0u16; 64];
            for i in 0..64 {
                masks[i] = if i == 63 { u64::MAX } else { (1u64 << (i + 1)) - 1 };
                accepted[i] = i as u16;
            }
            let mut positions = [0u32; 64];
            let mut cursor = cached_prefix_len;
            while cursor < full_aligned_tokens.len() {
                if cancel.is_cancelled() {
                    return Ok(());
                }
                let len = (full_aligned_tokens.len() - cursor).min(step_cap);
                let chunk = &full_aligned_tokens[cursor..cursor + len];
                let start_pos = cursor as u32;
                for (i, pos_slot) in positions.iter_mut().enumerate().take(len) {
                    *pos_slot = start_pos + (i as u32);
                }
                let visible_pages = (cursor + len).div_ceil(self.cfg.tokens_per_page);
                let page_slice = &borrowed_pages[..visible_pages];
                let page_indptr = [0u32, visible_pages as u32];
                let prefix_lens = [start_pos];
                let tree_indptr = [0u32, len as u32];

                {
                    let mut st = self.state.lock();
                    self.forward_internal(
                        &mut st,
                        chunk,
                        &LayerBatchTopology {
                            positions: &positions[..len],
                            page_table: page_slice,
                            page_indptr: &page_indptr,
                            prefix_lens: &prefix_lens,
                            tree_indptr: &tree_indptr,
                            causal_ancestor_mask: &masks[..len],
                        },
                        KvWriteMode::DirectCommit {
                            page_slice,
                            prefix_kv_len: cursor,
                            accepted: &accepted[..len],
                        },
                        LogitsMode::None,
                    )?;
                }
                cursor += len;
            }
            Ok(())
        })();

        self.unbind_sequence_without_release(maint_seq_id);
        result
    }

    fn ensure_seq_capacity(
        &self,
        st: &mut RunnerMutableState,
        seq_id: u64,
        required_tokens: usize,
    ) -> dreadnought_core::Result<()> {
        let needed_pages = required_tokens.div_ceil(self.cfg.tokens_per_page);
        let current_pages = st.seq_tables.get(&seq_id).map_or(0, |t| t.len());
        if needed_pages > current_pages {
            let new_pages = self.slab_allocator.alloc_pages(needed_pages - current_pages)?;
            st.seq_tables
                .entry(seq_id)
                .or_default()
                .extend_from_slice(&new_pages);
        }
        Ok(())
    }

    fn forward_internal(
        &self,
        st: &mut RunnerMutableState,
        tokens: &[u32],
        topo: &LayerBatchTopology<'_>,
        kv_mode: KvWriteMode<'_>,
        logits_mode: LogitsMode,
    ) -> dreadnought_core::Result<()> {
        let num_tokens = tokens.len();
        if num_tokens == 0 {
            return Ok(());
        }

        #[cfg(feature = "cuda")]
        if st.cuda.is_some() {
            let RunnerMutableState {
                ref mut cuda,
                ref mut logits_buf,
                ..
            } = *st;
            let gpu = cuda.as_mut().expect("checked is_some");
            gpu.forward_gpu(
                &self.cfg,
                &self.weights,
                tokens,
                topo.positions,
                topo.causal_ancestor_mask,
                topo.page_table,
                topo.page_indptr,
                topo.tree_indptr,
                topo.prefix_lens,
                logits_mode,
                kv_mode,
                logits_buf,
            )
            .map_err(to_core_err)?;
            return Ok(());
        }

        let h_dim = self.cfg.hidden_size;
        let kv_dim = self.cfg.num_kv_heads * self.cfg.head_dim;
        let vocab = self.weights.vocab_size;

        if st.hidden_buf.len() < num_tokens * h_dim {
            st.hidden_buf.resize(num_tokens * h_dim, 0.0);
            st.scratch = LayerScratch::with_capacity(num_tokens, &self.cfg);
        }
        if matches!(kv_mode, KvWriteMode::SnapshotToPendingTree)
            && st
                .pending_tree
                .layer_tree_kv
                .first()
                .is_some_and(|(tk, _)| tk.len() < num_tokens * kv_dim)
        {
            for (tk, tv) in &mut st.pending_tree.layer_tree_kv {
                tk.resize(num_tokens * kv_dim, 0.0);
                tv.resize(num_tokens * kv_dim, 0.0);
            }
        }
        match logits_mode {
            LogitsMode::None => {}
            LogitsMode::LastTokenOnly => {
                if st.final_norm_buf.len() < h_dim {
                    st.final_norm_buf.resize(h_dim, 0.0);
                }
                if st.logits_buf.len() < vocab {
                    st.logits_buf.resize(vocab, 0.0);
                }
            }
            LogitsMode::AllTokens => {
                if st.final_norm_buf.len() < num_tokens * h_dim {
                    st.final_norm_buf.resize(num_tokens * h_dim, 0.0);
                }
                if st.logits_buf.len() < num_tokens * vocab {
                    st.logits_buf.resize(num_tokens * vocab, 0.0);
                }
            }
        }

        gather_token_embeddings_f32(
            &self.weights.token_embd,
            tokens,
            h_dim,
            &mut st.hidden_buf[..num_tokens * h_dim],
        )
        .map_err(to_core_err)?;

        for (layer_idx, layer_w) in self.weights.layers.iter().enumerate() {
            let RunnerMutableState {
                ref mut layer_kv_slabs,
                ref mut hidden_buf,
                ref mut scratch,
                ref mut pending_tree,
                ..
            } = *st;
            forward_transformer_layer_f32(
                &self.cfg,
                layer_w,
                topo,
                &layer_kv_slabs[layer_idx],
                &mut hidden_buf[..num_tokens * h_dim],
                scratch,
            )
            .map_err(to_core_err)?;

            match kv_mode {
                KvWriteMode::SnapshotToPendingTree => {
                    let (ref mut dst_k, ref mut dst_v) = pending_tree.layer_tree_kv[layer_idx];
                    dst_k[..num_tokens * kv_dim]
                        .copy_from_slice(&scratch.tree_k[..num_tokens * kv_dim]);
                    dst_v[..num_tokens * kv_dim]
                        .copy_from_slice(&scratch.tree_v[..num_tokens * kv_dim]);
                }
                KvWriteMode::DirectCommit {
                    page_slice,
                    prefix_kv_len,
                    accepted,
                } => {
                    commit_accepted_tree_kv_to_slab(
                        &self.cfg,
                        &mut layer_kv_slabs[layer_idx],
                        page_slice,
                        prefix_kv_len,
                        0,
                        accepted,
                        scratch,
                    )
                    .map_err(to_core_err)?;
                }
            }
        }

        match logits_mode {
            LogitsMode::None => {}
            LogitsMode::LastTokenOnly => {
                let last_row = &st.hidden_buf[(num_tokens - 1) * h_dim..num_tokens * h_dim];
                rmsnorm_hidden_f32(
                    last_row,
                    &self.weights.output_norm,
                    &mut st.final_norm_buf[..h_dim],
                    1,
                    h_dim,
                    self.cfg.rms_norm_eps,
                )
                .map_err(to_core_err)?;

                quantized_linear_f32(
                    &st.final_norm_buf[..h_dim],
                    1,
                    &self.weights.lm_head,
                    None,
                    &mut st.logits_buf[..vocab],
                )
                .map_err(to_core_err)?;
            }
            LogitsMode::AllTokens => {
                rmsnorm_hidden_f32(
                    &st.hidden_buf[..num_tokens * h_dim],
                    &self.weights.output_norm,
                    &mut st.final_norm_buf[..num_tokens * h_dim],
                    num_tokens,
                    h_dim,
                    self.cfg.rms_norm_eps,
                )
                .map_err(to_core_err)?;

                quantized_linear_f32(
                    &st.final_norm_buf[..num_tokens * h_dim],
                    num_tokens,
                    &self.weights.lm_head,
                    None,
                    &mut st.logits_buf[..num_tokens * vocab],
                )
                .map_err(to_core_err)?;
            }
        }

        Ok(())
    }
}

impl TargetTreeRunner for LlamaQwenModelRunner {
    fn verify_packed_trees(&self, packed: &PackedTreeBatch) -> dreadnought_core::Result<Vec<Vec<f32>>> {
        let total_nodes = packed.packed_tokens.len();
        if total_nodes == 0 {
            return Ok(Vec::new());
        }
        let mut st = self.state.lock();
        st.pending_tree.seq_offsets.clear();
        let mut flat_page_table = std::mem::take(&mut st.flat_page_table);
        let mut page_indptr = std::mem::take(&mut st.page_indptr);
        let mut prefix_lens = std::mem::take(&mut st.prefix_lens);
        flat_page_table.clear();
        page_indptr.clear();
        prefix_lens.clear();
        page_indptr.push(0);

        let build_and_fwd = (|| -> dreadnought_core::Result<()> {
            for slice in &packed.slices {
                let max_after_commit = (slice.prefix_kv_len + slice.num_nodes) as usize;
                self.ensure_seq_capacity(&mut st, slice.seq_id, max_after_commit)?;
                let seq_pages = &st.seq_tables[&slice.seq_id];
                flat_page_table.extend_from_slice(seq_pages);
                page_indptr.push(flat_page_table.len() as u32);
                prefix_lens.push(slice.prefix_kv_len);
                st.pending_tree.seq_offsets.insert(
                    slice.seq_id,
                    (slice.token_offset as usize, slice.num_nodes as usize),
                );
            }

            self.forward_internal(
                &mut st,
                &packed.packed_tokens,
                &LayerBatchTopology {
                    positions: &packed.packed_positions,
                    page_table: &flat_page_table,
                    page_indptr: &page_indptr,
                    prefix_lens: &prefix_lens,
                    tree_indptr: &packed.tree_indptr,
                    causal_ancestor_mask: &packed.causal_ancestor_mask,
                },
                KvWriteMode::SnapshotToPendingTree,
                LogitsMode::AllTokens,
            )
        })();

        st.flat_page_table = flat_page_table;
        st.page_indptr = page_indptr;
        st.prefix_lens = prefix_lens;
        build_and_fwd?;

        let vocab = self.weights.vocab_size;
        let mut out = Vec::with_capacity(total_nodes);
        for i in 0..total_nodes {
            out.push(st.logits_buf[i * vocab..(i + 1) * vocab].to_vec());
        }
        Ok(out)
    }

    fn commit_accepted_kv_path(
        &self,
        seq_id: u64,
        prefix_kv_len: u32,
        accepted_kv_node_indices: &[u16],
    ) -> dreadnought_core::Result<()> {
        let mut st = self.state.lock();
        let Some(&(seq_tree_start, _)) = st.pending_tree.seq_offsets.get(&seq_id) else {
            return Ok(());
        };
        let target_len = (prefix_kv_len as usize) + accepted_kv_node_indices.len();
        self.ensure_seq_capacity(&mut st, seq_id, target_len)?;

        #[cfg(feature = "cuda")]
        if st.cuda.is_some() {
            let RunnerMutableState {
                ref mut cuda,
                ref seq_tables,
                ..
            } = *st;
            let seq_pages = &seq_tables[&seq_id];
            cuda.as_mut()
                .expect("checked is_some")
                .commit_pending_tree_kv_gpu(
                    &self.cfg,
                    seq_pages,
                    prefix_kv_len,
                    seq_tree_start,
                    accepted_kv_node_indices,
                )
                .map_err(to_core_err)?;
            st.seq_verified_len.insert(seq_id, target_len as u32);
            return Ok(());
        }

        let kv_dim = self.cfg.num_kv_heads * self.cfg.head_dim;
        let plane_elems = self.cfg.tokens_per_page * kv_dim;

        {
            let RunnerMutableState {
                ref mut layer_kv_slabs,
                ref seq_tables,
                ref pending_tree,
                ..
            } = *st;
            let seq_pages = &seq_tables[&seq_id];
            for (layer_idx, slab) in layer_kv_slabs.iter_mut().enumerate().take(self.cfg.num_layers) {
                let (ref src_tk, ref src_tv) = pending_tree.layer_tree_kv[layer_idx];
                for (step_offset, &local_node) in accepted_kv_node_indices.iter().enumerate() {
                    let abs_pos = (prefix_kv_len as usize) + step_offset;
                    let page_id = seq_pages[abs_pos / self.cfg.tokens_per_page].0 as usize;
                    let page_off = abs_pos % self.cfg.tokens_per_page;
                    let global_node = seq_tree_start + (local_node as usize);
                    let src_base = global_node * kv_dim;
                    let dst_k = page_id * (2 * plane_elems) + page_off * kv_dim;
                    let dst_v = dst_k + plane_elems;
                    slab[dst_k..dst_k + kv_dim].copy_from_slice(&src_tk[src_base..src_base + kv_dim]);
                    slab[dst_v..dst_v + kv_dim].copy_from_slice(&src_tv[src_base..src_base + kv_dim]);
                }
            }
        }
        st.seq_verified_len.insert(seq_id, target_len as u32);
        Ok(())
    }
}

impl DraftModelRunner for LlamaQwenModelRunner {
    fn forward_draft_frontier(
        &self,
        seq_id: u64,
        frontier: &[(u16, u32, u32)],
    ) -> dreadnought_core::Result<Vec<Vec<f32>>> {
        if frontier.is_empty() {
            return Ok(Vec::new());
        }
        let count = frontier.len();
        let tokens: Vec<u32> = frontier.iter().map(|&(_, tok, _)| tok).collect();
        let positions: Vec<u32> = frontier.iter().map(|&(_, _, pos)| pos).collect();
        let masks: Vec<u64> = (0..count).map(|i| 1u64 << i).collect();
        let prefix_pos = positions[0];

        let mut st = self.state.lock();
        self.ensure_seq_capacity(&mut st, seq_id, (prefix_pos as usize) + 1)?;
        let mut seq_pages = std::mem::take(&mut st.flat_page_table);
        seq_pages.clear();
        seq_pages.extend_from_slice(&st.seq_tables[&seq_id]);
        let page_indptr = [0u32, seq_pages.len() as u32];
        let prefix_lens = [prefix_pos];
        let tree_indptr = [0u32, count as u32];
        let accepted = [0u16];

        let fwd_res = self.forward_internal(
            &mut st,
            &tokens,
            &LayerBatchTopology {
                positions: &positions,
                page_table: &seq_pages,
                page_indptr: &page_indptr,
                prefix_lens: &prefix_lens,
                tree_indptr: &tree_indptr,
                causal_ancestor_mask: &masks,
            },
            KvWriteMode::DirectCommit {
                page_slice: &seq_pages,
                prefix_kv_len: prefix_pos as usize,
                accepted: &accepted,
            },
            LogitsMode::AllTokens,
        );
        st.flat_page_table = seq_pages;
        fwd_res?;

        let vocab = self.weights.vocab_size;
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            out.push(st.logits_buf[i * vocab..(i + 1) * vocab].to_vec());
        }
        Ok(out)
    }
}

/// Stage 1b dual-slab KV populator that computes real Transformer K/V projections across BOTH
/// the primary Target `LlamaQwenModelRunner` and optional co-resident Speculative Draft runner.
pub struct DualModelPrefixKvPopulator {
    target_runner: Arc<LlamaQwenModelRunner>,
    draft_runner: Option<Arc<LlamaQwenModelRunner>>,
    micro_chunk_tokens: usize,
    maint_seq_gen: AtomicU64,
}

impl DualModelPrefixKvPopulator {
    pub fn new(
        target_runner: Arc<LlamaQwenModelRunner>,
        draft_runner: Option<Arc<LlamaQwenModelRunner>>,
    ) -> KernelResult<Self> {
        if let Some(ref draft) = draft_runner {
            if target_runner.arch_config().tokens_per_page != draft.arch_config().tokens_per_page {
                return Err(KernelError::InvalidDimension(
                    "Target and Draft runners must share identical `tokens_per_page` for mirrored Stage 1b warming",
                ));
            }
        }
        Ok(Self {
            target_runner,
            draft_runner,
            micro_chunk_tokens: 32,
            maint_seq_gen: AtomicU64::new(u64::MAX / 2),
        })
    }

    pub fn with_micro_chunk_tokens(mut self, chunk_tokens: usize) -> Self {
        self.micro_chunk_tokens = chunk_tokens.clamp(4, 64);
        self
    }
}

impl PrefixKvPopulator for DualModelPrefixKvPopulator {
    fn populate_prefix_kv(
        &self,
        full_aligned_tokens: &[u32],
        cached_prefix_len: usize,
        full_block_table: &[PageId],
        cancel: &tokio_util::sync::CancellationToken,
    ) -> dreadnought_core::Result<()> {
        if cancel.is_cancelled() || cached_prefix_len >= full_aligned_tokens.len() {
            return Ok(());
        }
        let maint_id = self.maint_seq_gen.fetch_add(1, Ordering::Relaxed);
        self.target_runner.populate_borrowed_pages_preemptible(
            maint_id,
            full_aligned_tokens,
            cached_prefix_len,
            full_block_table,
            self.micro_chunk_tokens,
            cancel,
        )?;
        if cancel.is_cancelled() {
            return Ok(());
        }
        if let Some(ref draft) = self.draft_runner {
            draft.populate_borrowed_pages_preemptible(
                maint_id,
                full_aligned_tokens,
                cached_prefix_len,
                full_block_table,
                self.micro_chunk_tokens,
                cancel,
            )?;
        }
        Ok(())
    }
}

fn to_core_err(err: KernelError) -> DreadnoughtError {
    match err {
        KernelError::Core(c) => c,
        other => DreadnoughtError::WeightFormat {
            format: "LlamaQwenModelRunner",
            reason: other.to_string(),
        },
    }
}
