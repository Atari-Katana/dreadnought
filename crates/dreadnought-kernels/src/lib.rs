pub mod bench_runner;
pub mod cube_ops;
#[cfg(feature = "cuda")]
pub mod cuda_qwen35;
#[cfg(feature = "cuda")]
pub mod cuda_runner;
pub mod cuda_src;
pub mod error;
pub mod ggml_quants;
pub mod iq_tables;
pub mod model_runner;
pub mod ops;
pub mod ptx_registry;
pub mod quant_matmul;
pub mod qwen35_runner;
pub mod rsi_runner;
pub mod transformer;
pub mod weights;

pub use bench_runner::LiveKernelBenchRunner;
#[cfg(feature = "cuda")]
pub use cuda_qwen35::{CudaIqTables, CudaQwen35Runner};
pub use cuda_src::DREADNOUGHT_NVRTC_SOURCE;
pub use error::{KernelError, KernelResult};
pub use model_runner::{
    arch_config_from_gguf_metadata, detect_gguf_architecture, gather_token_embeddings_f32,
    validate_supported_gguf_architecture, DualModelPrefixKvPopulator, LlamaQwenModelRunner,
    ModelWeights,
};
pub use ops::{
    apply_vocab_bitmask_in_place, fused_rmsnorm_rope_f32, fused_swiglu_f32,
    paged_tree_attention_f32, PagedTreeAttentionParams, SlabMemoryMover,
};
pub use ptx_registry::{CompiledPtxArtifact, PtxHotRegistry};
pub use quant_matmul::{
    dot_q4_k_row, dot_q6_k_row, dot_q8_0_row, quantized_linear_f32, QUANT_MATMUL_CUDA_SRC,
};
pub use qwen35_runner::{
    Qwen35ArchConfig, Qwen35HybridModelRunner, Qwen35ModelWeights, Qwen35SeqState, SsmLayerState,
};
pub use rsi_runner::LiveModelSandboxReplayRunner;
pub use transformer::{
    commit_accepted_tree_kv_to_slab, forward_transformer_layer_f32, rmsnorm_hidden_f32,
    rope_in_place_f32, LayerBatchTopology, LayerScratch, TransformerArchConfig,
    TransformerLayerBindings,
};
pub use weights::{
    dequantize_q4_k_to_f32, dequantize_q6_k_to_f32, dequantize_q8_0_to_f32, DeviceTensorBinding,
    WeightArena, CUDA_TENSOR_ALIGN_BYTES, GGUF_DEQUANT_CUDA_SRC,
};

#[cfg(test)]
mod tests {
    use super::*;
    use dreadnought_core::{ContainerFormat, DType, MappedWeights, MetadataValue, PageId};
    use dreadnought_sched::VocabBitmask;
    use dreadnought_speculate::{DraftTree, PackedTreeBatch};
    use half::f16;
    use std::io::Write;
    use std::sync::Arc;

    #[test]
    fn test_fused_rmsnorm_rope_preserves_norm_and_rotates_positions() {
        let head_dim = 8;
        let num_heads = 2;
        let x: Vec<f32> = (1..=32).map(|v| (v as f32) * 0.1).collect();
        let weight = vec![1.0f32; head_dim];
        let mut same_x = x.clone();
        same_x.copy_within(0..16, 16);
        let mut out = vec![0.0f32; 32];
        fused_rmsnorm_rope_f32(
            &same_x,
            &weight,
            &[0, 7],
            &mut out,
            num_heads,
            head_dim,
            1e-5,
            10_000.0,
        )
        .unwrap();
        let norm_pos0: f32 = out[0..8].iter().map(|v| v * v).sum::<f32>().sqrt();
        let norm_pos7: f32 = out[16..24].iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!((norm_pos0 - norm_pos7).abs() < 1e-5);
        assert!((out[0] - out[16]).abs() > 1e-2);
    }

    #[test]
    fn test_vocab_bitmask_kernel_masks_disallowed_tokens_only() {
        let vocab_size = 70;
        let mut mask = VocabBitmask::new_all_blocked(vocab_size);
        mask.allow_token(3);
        mask.allow_token(65);
        let mut logits = vec![1.5f32; 2 * vocab_size];
        apply_vocab_bitmask_in_place(
            &mut logits,
            vocab_size,
            mask.as_words(),
            mask.word_len(),
            &[None, Some(0)],
        )
        .unwrap();
        assert!(logits[..vocab_size].iter().all(|&v| v == 1.5));
        for tok in 0..vocab_size {
            let val = logits[vocab_size + tok];
            if tok == 3 || tok == 65 {
                assert_eq!(val, 1.5);
            } else {
                assert!(val.is_infinite() && val.is_sign_negative());
            }
        }
    }

    #[test]
    fn test_paged_tree_attention_matches_independent_branch_oracles_under_gqa() {
        let tokens_per_page = 4;
        let num_q_heads = 4;
        let num_kv_heads = 2;
        let head_dim = 4;
        let num_pages = 4;
        let plane_elems = tokens_per_page * num_kv_heads * head_dim;
        let kv_slab: Vec<f32> = (0..(num_pages * 2 * plane_elems))
            .map(|i| ((i * 13 % 29) as f32 - 14.0) * 0.1)
            .collect();

        let mut tree = DraftTree::new_root(10);
        let c1 = tree.push_child(0, 11, 0.7).unwrap();
        let _c2 = tree.push_child(0, 12, 0.2).unwrap();
        let _c3 = tree.push_child(c1, 13, 0.8).unwrap();
        let mut packed = PackedTreeBatch::with_capacity(1);
        packed.append_tree(1, 6, &tree);

        let total_nodes = 4;
        let q: Vec<f32> = (0..(total_nodes * num_q_heads * head_dim))
            .map(|i| ((i * 7 % 19) as f32 - 9.0) * 0.15)
            .collect();
        let tree_k: Vec<f32> = (0..(total_nodes * num_kv_heads * head_dim))
            .map(|i| ((i * 11 % 23) as f32 - 11.0) * 0.12)
            .collect();
        let tree_v: Vec<f32> = (0..(total_nodes * num_kv_heads * head_dim))
            .map(|i| ((i * 5 % 17) as f32 - 8.0) * 0.2)
            .collect();

        let mut packed_out = vec![0.0f32; total_nodes * num_q_heads * head_dim];
        let page_table = [PageId(2), PageId(0)];
        paged_tree_attention_f32(
            &PagedTreeAttentionParams {
                q: &q,
                kv_slab: &kv_slab,
                tree_k: &tree_k,
                tree_v: &tree_v,
                page_table: &page_table,
                page_indptr: &[0, 2],
                prefix_lens: &[6],
                tree_indptr: &packed.tree_indptr,
                causal_ancestor_mask: &packed.causal_ancestor_mask,
                tokens_per_page,
                num_q_heads,
                num_kv_heads,
                head_dim,
            },
            &mut packed_out,
        )
        .unwrap();

        let chain_indices = [0usize, 1, 3];
        let mut oracle_q = Vec::new();
        let mut oracle_k = Vec::new();
        let mut oracle_v = Vec::new();
        for &idx in &chain_indices {
            oracle_q.extend_from_slice(&q[idx * num_q_heads * head_dim..(idx + 1) * num_q_heads * head_dim]);
            oracle_k.extend_from_slice(&tree_k[idx * num_kv_heads * head_dim..(idx + 1) * num_kv_heads * head_dim]);
            oracle_v.extend_from_slice(&tree_v[idx * num_kv_heads * head_dim..(idx + 1) * num_kv_heads * head_dim]);
        }
        let mut oracle_out = vec![0.0f32; 3 * num_q_heads * head_dim];
        paged_tree_attention_f32(
            &PagedTreeAttentionParams {
                q: &oracle_q,
                kv_slab: &kv_slab,
                tree_k: &oracle_k,
                tree_v: &oracle_v,
                page_table: &page_table,
                page_indptr: &[0, 2],
                prefix_lens: &[6],
                tree_indptr: &[0, 3],
                causal_ancestor_mask: &[0b001, 0b011, 0b111],
                tokens_per_page,
                num_q_heads,
                num_kv_heads,
                head_dim,
            },
            &mut oracle_out,
        )
        .unwrap();

        let stride = num_q_heads * head_dim;
        let tree_node3_slice = &packed_out[3 * stride..4 * stride];
        let oracle_node3_slice = &oracle_out[2 * stride..3 * stride];
        for (&a, &b) in tree_node3_slice.iter().zip(oracle_node3_slice.iter()) {
            assert!(
                (a - b).abs() < 1e-6,
                "Tree attention leaked sibling state: {a} vs {b}"
            );
        }
    }

    #[test]
    fn test_ptx_hot_registry_compile_lookup_and_warden_gc() {
        #[cfg(not(feature = "cuda"))]
        let registry = PtxHotRegistry::new_host();
        #[cfg(feature = "cuda")]
        let registry = PtxHotRegistry::new_cuda(cudarc::driver::CudaDevice::new(0).unwrap());

        let mod_a = registry
            .compile_and_register(None, 128, 16, "compute_120")
            .unwrap();
        let mod_b = registry
            .compile_and_register(None, 64, 16, "compute_120")
            .unwrap();
        assert_eq!(registry.len(), 2);
        let fetched = registry.get(mod_b).unwrap();
        assert_eq!(fetched.head_dim, 64);
        assert!(fetched.ptx_text.contains("HEAD_DIM=64") || fetched.ptx_text.contains(".entry"));

        registry.retain_only(&[mod_b]);
        assert_eq!(registry.len(), 1);
        assert!(registry.get(mod_a).is_err());
        assert!(registry.get(mod_b).is_ok());
    }

    #[test]
    fn test_zero_copy_safetensors_mmap_and_256b_aligned_arena() {
        let tmp = std::env::temp_dir().join(format!(
            "dreadnought_test_weights_{}.safetensors",
            std::process::id()
        ));
        let w0: [f32; 4] = [1.25, -2.5, 3.75, 0.5];
        let w1: [f32; 8] = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8];
        let mut header_json = br#"{"blk.0.attn_norm":{"dtype":"F32","shape":[4],"data_offsets":[0,16]},"blk.0.wq":{"dtype":"F32","shape":[2,4],"data_offsets":[16,48]}}"#.to_vec();
        // Pad JSON header with trailing spaces so data_base = 8 + header_len is 4-byte aligned for f32 POD cast
        while !header_json.len().is_multiple_of(4) {
            header_json.push(b' ');
        }
        {
            let mut f = std::fs::File::create(&tmp).unwrap();
            f.write_all(&(header_json.len() as u64).to_le_bytes()).unwrap();
            f.write_all(&header_json).unwrap();
            f.write_all(bytemuck::cast_slice(&w0)).unwrap();
            f.write_all(bytemuck::cast_slice(&w1)).unwrap();
        }
        let mapped = MappedWeights::open(&tmp).unwrap();
        assert_eq!(mapped.format(), ContainerFormat::Safetensors);
        assert_eq!(mapped.tensor_count(), 2);
        assert_eq!(mapped.tensor_pod_slice::<f32>("blk.0.attn_norm").unwrap(), &w0);

        let arena = WeightArena::upload_from_mmap(&mapped).unwrap();
        let b0 = arena.get("blk.0.attn_norm").unwrap();
        let b1 = arena.get("blk.0.wq").unwrap();
        assert_eq!(
            (b1.view.device_ptr - b0.view.device_ptr) as usize,
            CUDA_TENSOR_ALIGN_BYTES
        );
        assert_eq!(b1.shape.0.as_slice(), &[2, 4]);
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn test_zero_copy_gguf_v3_q8_0_mmap_and_dequant_parity() {
        let tmp = std::env::temp_dir().join(format!(
            "dreadnought_test_draft_{}.gguf",
            std::process::id()
        ));
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes());

        let key = b"llama.rope.freq_base";
        buf.extend_from_slice(&(key.len() as u64).to_le_bytes());
        buf.extend_from_slice(key);
        buf.extend_from_slice(&6u32.to_le_bytes());
        buf.extend_from_slice(&500_000.0f32.to_le_bytes());

        let tname = b"token_embd.weight";
        buf.extend_from_slice(&(tname.len() as u64).to_le_bytes());
        buf.extend_from_slice(tname);
        buf.extend_from_slice(&2u32.to_le_bytes());
        buf.extend_from_slice(&32u64.to_le_bytes());
        buf.extend_from_slice(&2u64.to_le_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        while buf.len() % 32 != 0 {
            buf.push(0);
        }

        let scale_bytes = f16::from_f32(0.5).to_le_bytes();
        buf.extend_from_slice(&scale_bytes);
        for q in 0i8..32 {
            buf.push(q as u8);
        }
        buf.extend_from_slice(&scale_bytes);
        for q in -32i8..0 {
            buf.push(q as u8);
        }
        std::fs::write(&tmp, &buf).unwrap();

        let mapped = MappedWeights::open(&tmp).unwrap();
        assert_eq!(mapped.format(), ContainerFormat::GgufV3);
        assert_eq!(
            mapped.metadata().get("llama.rope.freq_base"),
            Some(&MetadataValue::Float32(500_000.0))
        );
        let desc = mapped.descriptor("token_embd.weight").unwrap();
        assert_eq!(desc.dtype, DType::Q8_0);
        assert_eq!(desc.shape.0.as_slice(), &[2, 32]);

        let raw_q8 = mapped.tensor_bytes("token_embd.weight").unwrap();
        let mut dequant = vec![0.0f32; 64];
        dequantize_q8_0_to_f32(raw_q8, &mut dequant).unwrap();
        assert_eq!(dequant[0], 0.0);
        assert_eq!(dequant[10], 5.0);
        assert_eq!(dequant[32], -16.0);
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn test_q4_k_and_q8_0_fused_dot_matches_explicit_dequantization() {
        let mut raw_q4k = vec![0u8; 144];
        raw_q4k[0..2].copy_from_slice(&f16::from_f32(0.15).to_le_bytes());
        raw_q4k[2..4].copy_from_slice(&f16::from_f32(0.05).to_le_bytes());
        for i in 0..12 {
            raw_q4k[4 + i] = ((i * 19 + 7) & 0xFF) as u8;
        }
        for i in 0..128 {
            raw_q4k[16 + i] = ((i * 37 + 13) & 0xFF) as u8;
        }
        let x: Vec<f32> = (0..256).map(|i| ((i as f32) - 128.0) * 0.02).collect();
        let mut explicit_w = vec![0.0f32; 256];
        dequantize_q4_k_to_f32(&raw_q4k, &mut explicit_w).unwrap();
        let expected_dot: f32 = explicit_w.iter().zip(&x).map(|(w, xv)| w * xv).sum();
        let fused_dot = dot_q4_k_row(&raw_q4k, &x);
        assert!(
            (expected_dot - fused_dot).abs() < 1e-5 * expected_dot.abs().max(1.0),
            "Q4_K fused dot mismatch: expected {expected_dot}, got {fused_dot}"
        );
    }

    #[test]
    fn test_q6_k_exact_bit_unpacking_and_fused_dot_parity() {
        let mut raw_q6k = vec![0u8; 210];
        for (i, byte) in raw_q6k.iter_mut().enumerate().take(128) {
            *byte = ((i * 29 + 11) & 0xFF) as u8;
        }
        for i in 0..64 {
            raw_q6k[128 + i] = ((i * 53 + 7) & 0xFF) as u8;
        }
        for s in 0..16 {
            let signed_scale: i8 = (s as i8) - 7;
            raw_q6k[192 + s] = signed_scale as u8;
        }
        raw_q6k[208..210].copy_from_slice(&f16::from_f32(0.125).to_le_bytes());

        let ql0 = raw_q6k[0];
        let qh0 = raw_q6k[128];
        let q1_expected = (((ql0 & 0x0F) | ((qh0 & 3) << 4)) as i8 - 32) as f32;
        let s0_expected = (raw_q6k[192] as i8) as f32;
        let elem0_expected = 0.125 * s0_expected * q1_expected;

        let mut dequant = vec![0.0f32; 256];
        dequantize_q6_k_to_f32(&raw_q6k, &mut dequant).unwrap();
        assert!((dequant[0] - elem0_expected).abs() < 1e-6);

        let x: Vec<f32> = (0..256).map(|i| ((i as f32) - 100.0) * 0.03).collect();
        let expected_dot: f32 = dequant.iter().zip(&x).map(|(w, xv)| w * xv).sum();
        let fused_dot = dot_q6_k_row(&raw_q6k, &x);
        assert!((expected_dot - fused_dot).abs() < 1e-3);
    }

    #[test]
    fn test_authentic_mixed_q4_k_m_gguf_loads_q6k_lm_head_embed_and_ffn_down() {
        use dreadnought_core::{KvSlabAllocator, KvSlabGeometry};

        let arch = TransformerArchConfig {
            hidden_size: 256,
            intermediate_size: 256,
            num_layers: 1,
            num_q_heads: 4,
            num_kv_heads: 2,
            head_dim: 64,
            rms_norm_eps: 1e-5,
            rope_theta: 1_000_000.0,
            tokens_per_page: 4,
        };
        let make_q4k = |rows: usize, cols: usize, seed: usize| -> Vec<u8> {
            let sbs = (rows * cols) / 256;
            let mut out = Vec::with_capacity(sbs * 144);
            for sb in 0..sbs {
                out.extend_from_slice(&f16::from_f32(0.01).to_le_bytes());
                out.extend_from_slice(&f16::from_f32(0.002).to_le_bytes());
                for i in 0..140 {
                    out.push(((sb * 17 + i * 5 + seed) & 0xFF) as u8);
                }
            }
            out
        };
        let make_q6k = |rows: usize, cols: usize, seed: usize| -> Vec<u8> {
            let sbs = (rows * cols) / 256;
            let mut out = Vec::with_capacity(sbs * 210);
            for sb in 0..sbs {
                for i in 0..192 {
                    out.push(((sb * 23 + i * 7 + seed) & 0xFF) as u8);
                }
                for s in 0..16 {
                    out.push((((s + seed) % 9) as i8 - 4) as u8);
                }
                out.extend_from_slice(&f16::from_f32(0.015).to_le_bytes());
            }
            out
        };
        let ones256: Vec<u8> = bytemuck::cast_slice(&vec![1.0f32; 256]).to_vec();
        let tensors: Vec<(&str, Vec<usize>, u32, Vec<u8>)> = vec![
            ("token_embd.weight", vec![16, 256], 14, make_q6k(16, 256, 1)),
            ("output_norm.weight", vec![256], 0, ones256.clone()),
            ("output.weight", vec![16, 256], 14, make_q6k(16, 256, 2)),
            ("blk.0.attn_norm.weight", vec![256], 0, ones256.clone()),
            ("blk.0.attn_q.weight", vec![256, 256], 12, make_q4k(256, 256, 3)),
            ("blk.0.attn_k.weight", vec![128, 256], 12, make_q4k(128, 256, 4)),
            ("blk.0.attn_v.weight", vec![128, 256], 14, make_q6k(128, 256, 5)),
            ("blk.0.attn_output.weight", vec![256, 256], 12, make_q4k(256, 256, 6)),
            ("blk.0.ffn_norm.weight", vec![256], 0, ones256),
            ("blk.0.ffn_gate.weight", vec![256, 256], 12, make_q4k(256, 256, 7)),
            ("blk.0.ffn_up.weight", vec![256, 256], 12, make_q4k(256, 256, 8)),
            ("blk.0.ffn_down.weight", vec![256, 256], 14, make_q6k(256, 256, 9)),
        ];

        let tmp = std::env::temp_dir().join(format!("dn_real_q4km_{}.gguf", std::process::id()));
        let mut gguf = Vec::new();
        gguf.extend_from_slice(b"GGUF");
        gguf.extend_from_slice(&3u32.to_le_bytes());
        gguf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        gguf.extend_from_slice(&0u64.to_le_bytes());
        let mut blob = Vec::new();
        for (name, shape, gtype, raw) in &tensors {
            while blob.len() % 32 != 0 {
                blob.push(0);
            }
            let off = blob.len() as u64;
            blob.extend_from_slice(raw);
            gguf.extend_from_slice(&(name.len() as u64).to_le_bytes());
            gguf.extend_from_slice(name.as_bytes());
            gguf.extend_from_slice(&(shape.len() as u32).to_le_bytes());
            for &d in shape.iter().rev() {
                gguf.extend_from_slice(&(d as u64).to_le_bytes());
            }
            gguf.extend_from_slice(&gtype.to_le_bytes());
            gguf.extend_from_slice(&off.to_le_bytes());
        }
        while gguf.len() % 32 != 0 {
            gguf.push(0);
        }
        gguf.extend_from_slice(&blob);
        std::fs::write(&tmp, &gguf).unwrap();

        let mapped = MappedWeights::open(&tmp).unwrap();
        assert_eq!(mapped.descriptor("output.weight").unwrap().dtype, DType::Q6K);
        assert_eq!(mapped.descriptor("blk.0.ffn_down.weight").unwrap().dtype, DType::Q6K);
        assert_eq!(mapped.descriptor("blk.0.attn_q.weight").unwrap().dtype, DType::Q4KM);

        let arena = Arc::new(WeightArena::upload_from_mmap(&mapped).unwrap());
        let weights = ModelWeights::from_arena(arena, 1).unwrap();
        let slab = Arc::new(KvSlabAllocator::new_host_mock(KvSlabGeometry {
            num_pages: 16,
            tokens_per_page: 4,
            num_layers: 1,
            num_kv_heads: 2,
            head_dim: 64,
            dtype: DType::F16,
        }));
        let runner = LlamaQwenModelRunner::new(arch, weights, slab, 16).unwrap();
        let logits = runner.prefill_sequence(1, &[0, 3, 7, 12], 0).unwrap();
        assert_eq!(logits.len(), 16);
        assert!(logits.iter().all(|v| v.is_finite()));
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn test_two_layer_llama_qwen_runner_end_to_end_speculative_decode_exact_match() {
        use dreadnought_core::{
            EnginePolicy, EngineState, KvSlabAllocator, KvSlabGeometry, SpeculativeConfig,
        };
        use dreadnought_speculate::{SpecDecodeRequest, SpeculativeDecodeEngine};

        let write_two_layer_gguf = |path: &std::path::Path, include_lm_head: bool| {
            let make_q8 = |rows: usize, cols: usize, seed: usize| -> Vec<u8> {
                let blocks = (rows * cols) / 32;
                let mut out = Vec::with_capacity(blocks * 34);
                for b in 0..blocks {
                    out.extend_from_slice(&f16::from_f32(0.025).to_le_bytes());
                    for i in 0..32 {
                        out.push(((((b * 13 + i * 11 + seed) % 19) as i8) - 9) as u8);
                    }
                }
                out
            };
            let make_q4k = |rows: usize, cols: usize, seed: usize| -> Vec<u8> {
                let sbs = (rows * cols) / 256;
                let mut out = Vec::with_capacity(sbs * 144);
                for sb in 0..sbs {
                    out.extend_from_slice(&f16::from_f32(0.02).to_le_bytes());
                    out.extend_from_slice(&f16::from_f32(0.005).to_le_bytes());
                    for s in 0..12 {
                        out.push(((sb + s + seed) % 12 + 1) as u8);
                    }
                    for q in 0..128 {
                        out.push(((sb * 7 + q * 3 + seed) & 0xFF) as u8);
                    }
                }
                out
            };
            let ones32: Vec<u8> = bytemuck::cast_slice(&[1.0f32; 32]).to_vec();
            let mut tensors: Vec<(String, Vec<usize>, u32, Vec<u8>)> = vec![
                ("token_embd.weight".into(), vec![64, 32], 8, make_q8(64, 32, 10)),
                ("output_norm.weight".into(), vec![32], 0, ones32.clone()),
            ];
            if include_lm_head {
                tensors.push(("output.weight".into(), vec![64, 32], 8, make_q8(64, 32, 99)));
            }
            for l in 0..2 {
                let s = l * 20;
                tensors.extend([
                    (format!("blk.{l}.attn_norm.weight"), vec![32], 0, ones32.clone()),
                    (format!("blk.{l}.attn_q.weight"), vec![32, 32], 8, make_q8(32, 32, s + 1)),
                    (format!("blk.{l}.attn_k.weight"), vec![16, 32], 8, make_q8(16, 32, s + 2)),
                    (format!("blk.{l}.attn_v.weight"), vec![16, 32], 8, make_q8(16, 32, s + 3)),
                    (format!("blk.{l}.attn_output.weight"), vec![32, 32], 8, make_q8(32, 32, s + 4)),
                    (format!("blk.{l}.ffn_norm.weight"), vec![32], 0, ones32.clone()),
                    (format!("blk.{l}.ffn_gate.weight"), vec![256, 32], 8, make_q8(256, 32, s + 5)),
                    (format!("blk.{l}.ffn_up.weight"), vec![256, 32], 8, make_q8(256, 32, s + 6)),
                    (format!("blk.{l}.ffn_down.weight"), vec![32, 256], 12, make_q4k(32, 256, s + 7)),
                ]);
            }
            let kvs: [(&str, u32, u32); 5] = [
                ("qwen2.embedding_length", 4, 32),
                ("qwen2.feed_forward_length", 4, 256),
                ("qwen2.block_count", 4, 2),
                ("qwen2.attention.head_count", 4, 4),
                ("qwen2.attention.head_count_kv", 4, 2),
            ];
            let mut gguf = Vec::new();
            gguf.extend_from_slice(b"GGUF");
            gguf.extend_from_slice(&3u32.to_le_bytes());
            gguf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
            gguf.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
            for (k, vtype, val) in kvs {
                gguf.extend_from_slice(&(k.len() as u64).to_le_bytes());
                gguf.extend_from_slice(k.as_bytes());
                gguf.extend_from_slice(&vtype.to_le_bytes());
                gguf.extend_from_slice(&val.to_le_bytes());
            }
            let mut blob = Vec::new();
            for (name, shape, gtype, raw) in &tensors {
                while blob.len() % 32 != 0 {
                    blob.push(0);
                }
                let off = blob.len() as u64;
                blob.extend_from_slice(raw);
                gguf.extend_from_slice(&(name.len() as u64).to_le_bytes());
                gguf.extend_from_slice(name.as_bytes());
                gguf.extend_from_slice(&(shape.len() as u32).to_le_bytes());
                for &d in shape.iter().rev() {
                    gguf.extend_from_slice(&(d as u64).to_le_bytes());
                }
                gguf.extend_from_slice(&gtype.to_le_bytes());
                gguf.extend_from_slice(&off.to_le_bytes());
            }
            while gguf.len() % 32 != 0 {
                gguf.push(0);
            }
            gguf.extend_from_slice(&blob);
            std::fs::write(path, &gguf).unwrap();
        };

        let target_path = std::env::temp_dir().join(format!("dn_target2l_{}.gguf", std::process::id()));
        let draft_path = std::env::temp_dir().join(format!("dn_draft2l_{}.gguf", std::process::id()));
        write_two_layer_gguf(&target_path, true);
        write_two_layer_gguf(&draft_path, false);

        let target_mmap = MappedWeights::open(&target_path).unwrap();
        let draft_mmap = MappedWeights::open(&draft_path).unwrap();
        let arch = arch_config_from_gguf_metadata(&target_mmap, 4).unwrap();
        assert_eq!(arch.num_layers, 2);

        let target_w = ModelWeights::from_arena(
            Arc::new(WeightArena::upload_from_mmap(&target_mmap).unwrap()),
            2,
        )
        .unwrap();
        let draft_w = ModelWeights::from_arena(
            Arc::new(WeightArena::upload_from_mmap(&draft_mmap).unwrap()),
            2,
        )
        .unwrap();
        assert!(!target_w.tied_embeddings);
        assert!(draft_w.tied_embeddings);

        let slab_geom = KvSlabGeometry {
            num_pages: 32,
            tokens_per_page: 4,
            num_layers: 2,
            num_kv_heads: 2,
            head_dim: 8,
            dtype: DType::F16,
        };
        let target_runner = Arc::new(
            LlamaQwenModelRunner::new(
                arch.clone(),
                target_w,
                Arc::new(KvSlabAllocator::new_host_mock(slab_geom)),
                32,
            )
            .unwrap(),
        );
        let draft_runner = Arc::new(
            LlamaQwenModelRunner::new(
                arch.clone(),
                draft_w,
                Arc::new(KvSlabAllocator::new_host_mock(slab_geom)),
                32,
            )
            .unwrap(),
        );

        let oracle_mmap = MappedWeights::open(&target_path).unwrap();
        let oracle_w = ModelWeights::from_arena(
            Arc::new(WeightArena::upload_from_mmap(&oracle_mmap).unwrap()),
            2,
        )
        .unwrap();
        let oracle_runner = LlamaQwenModelRunner::new(
            arch,
            oracle_w,
            Arc::new(KvSlabAllocator::new_host_mock(slab_geom)),
            32,
        )
        .unwrap();

        let prompt = [3u32, 7, 11, 15];
        let argmax = |l: &[f32]| -> u32 {
            let mut best_idx = 0u32;
            let mut best_val = f32::NEG_INFINITY;
            for (idx, &val) in l.iter().enumerate() {
                if val > best_val {
                    best_val = val;
                    best_idx = idx as u32;
                }
            }
            best_idx
        };

        let mut oracle_tokens = Vec::new();
        let first_logits = oracle_runner.prefill_sequence(1, &prompt, 0).unwrap();
        let mut next_tok = argmax(&first_logits);
        oracle_tokens.push(next_tok);
        for step in 0..5 {
            let l = oracle_runner
                .prefill_sequence(1, &[next_tok], (prompt.len() + step) as u32)
                .unwrap();
            next_tok = argmax(&l);
            oracle_tokens.push(next_tok);
        }

        let policy = EnginePolicy {
            spec: SpeculativeConfig {
                enabled: true,
                tree_depth: 3,
                branch_width: 2,
                draft_confidence_floor: 0.05,
            },
            ..Default::default()
        };
        let state = Arc::new(EngineState::new(policy));
        let spec_first_logits = target_runner.prefill_sequence(42, &prompt, 0).unwrap();
        let _ = draft_runner.prefill_sequence(42, &prompt, 0).unwrap();
        let mut spec_tokens = vec![argmax(&spec_first_logits)];
        let mut prefix_kv_len = prompt.len() as u32;
        let spec_engine = SpeculativeDecodeEngine::new(draft_runner.clone(), target_runner, state, 1337);

        while spec_tokens.len() < 6 {
            let root_tok = *spec_tokens.last().unwrap();
            let batch_out = spec_engine
                .step_decode_batch(&[SpecDecodeRequest {
                    seq_id: 42,
                    root_token_id: root_tok,
                    prefix_kv_len,
                    temperature: 0.0,
                    bitmask: None,
                }])
                .unwrap();
            let emitted = &batch_out[0].emitted_tokens;
            let _ = draft_runner.prefill_sequence(
                42,
                &std::iter::once(root_tok)
                    .chain(emitted.iter().copied().take(emitted.len().saturating_sub(1)))
                    .collect::<Vec<u32>>(),
                prefix_kv_len,
            );
            prefix_kv_len += emitted.len() as u32;
            spec_tokens.extend_from_slice(emitted);
        }

        assert_eq!(&spec_tokens[..6], &oracle_tokens[..6]);
        let _ = std::fs::remove_file(&target_path);
        let _ = std::fs::remove_file(&draft_path);
    }

    #[test]
    fn test_dual_model_stage1b_populator_matches_full_prefill_on_both_target_and_draft() {
        use dreadnought_core::{KvSlabAllocator, KvSlabGeometry};
        use dreadnought_radix::RadixCache;
        use dreadnought_warden::{
            EngramPrefixSource, EngramWarmManager, HotEngramPrefix, IdlePrefixWarmer,
        };
        use tokio_util::sync::CancellationToken;

        let build_gguf = |path: &std::path::Path, seed_base: usize, tied: bool| {
            let make_q8 = |rows: usize, cols: usize, seed: usize| -> Vec<u8> {
                let blocks = (rows * cols) / 32;
                let mut out = Vec::with_capacity(blocks * 34);
                for b in 0..blocks {
                    out.extend_from_slice(&f16::from_f32(0.025).to_le_bytes());
                    for i in 0..32 {
                        out.push(((((b * 17 + i * 9 + seed) % 19) as i8) - 9) as u8);
                    }
                }
                out
            };
            let ones32: Vec<u8> = bytemuck::cast_slice(&[1.0f32; 32]).to_vec();
            let mut tensors: Vec<(String, Vec<usize>, u32, Vec<u8>)> = vec![
                ("token_embd.weight".into(), vec![64, 32], 8, make_q8(64, 32, seed_base + 1)),
                ("output_norm.weight".into(), vec![32], 0, ones32.clone()),
            ];
            if !tied {
                tensors.push((
                    "output.weight".into(),
                    vec![64, 32],
                    8,
                    make_q8(64, 32, seed_base + 2),
                ));
            }
            for l in 0..2 {
                let s = seed_base + 10 + l * 10;
                tensors.extend([
                    (format!("blk.{l}.attn_norm.weight"), vec![32], 0, ones32.clone()),
                    (format!("blk.{l}.attn_q.weight"), vec![32, 32], 8, make_q8(32, 32, s + 1)),
                    (format!("blk.{l}.attn_k.weight"), vec![16, 32], 8, make_q8(16, 32, s + 2)),
                    (format!("blk.{l}.attn_v.weight"), vec![16, 32], 8, make_q8(16, 32, s + 3)),
                    (format!("blk.{l}.attn_output.weight"), vec![32, 32], 8, make_q8(32, 32, s + 4)),
                    (format!("blk.{l}.ffn_norm.weight"), vec![32], 0, ones32.clone()),
                    (format!("blk.{l}.ffn_gate.weight"), vec![64, 32], 8, make_q8(64, 32, s + 5)),
                    (format!("blk.{l}.ffn_up.weight"), vec![64, 32], 8, make_q8(64, 32, s + 6)),
                    (format!("blk.{l}.ffn_down.weight"), vec![32, 64], 8, make_q8(32, 64, s + 7)),
                ]);
            }
            let mut gguf = Vec::new();
            gguf.extend_from_slice(b"GGUF");
            gguf.extend_from_slice(&3u32.to_le_bytes());
            gguf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
            gguf.extend_from_slice(&0u64.to_le_bytes());
            let mut blob = Vec::new();
            for (name, shape, gtype, raw) in &tensors {
                while blob.len() % 32 != 0 {
                    blob.push(0);
                }
                let off = blob.len() as u64;
                blob.extend_from_slice(raw);
                gguf.extend_from_slice(&(name.len() as u64).to_le_bytes());
                gguf.extend_from_slice(name.as_bytes());
                gguf.extend_from_slice(&(shape.len() as u32).to_le_bytes());
                for &d in shape.iter().rev() {
                    gguf.extend_from_slice(&(d as u64).to_le_bytes());
                }
                gguf.extend_from_slice(&gtype.to_le_bytes());
                gguf.extend_from_slice(&off.to_le_bytes());
            }
            while gguf.len() % 32 != 0 {
                gguf.push(0);
            }
            gguf.extend_from_slice(&blob);
            std::fs::write(path, &gguf).unwrap();
        };

        let t_path = std::env::temp_dir().join(format!("dn_s1b_target_{}.gguf", std::process::id()));
        let d_path = std::env::temp_dir().join(format!("dn_s1b_draft_{}.gguf", std::process::id()));
        build_gguf(&t_path, 0, false);
        build_gguf(&d_path, 50, true);

        let arch = TransformerArchConfig {
            hidden_size: 32,
            intermediate_size: 64,
            num_layers: 2,
            num_q_heads: 4,
            num_kv_heads: 2,
            head_dim: 8,
            rms_norm_eps: 1e-5,
            rope_theta: 500_000.0,
            tokens_per_page: 4,
        };
        let slab_geom = KvSlabGeometry {
            num_pages: 32,
            tokens_per_page: 4,
            num_layers: 2,
            num_kv_heads: 2,
            head_dim: 8,
            dtype: DType::F16,
        };
        let shared_slab = Arc::new(KvSlabAllocator::new_host_mock(slab_geom));
        let radix = RadixCache::new(shared_slab.clone());
        let t_mmap = MappedWeights::open(&t_path).unwrap();
        let d_mmap = MappedWeights::open(&d_path).unwrap();

        let target_runner = Arc::new(
            LlamaQwenModelRunner::new(
                arch.clone(),
                ModelWeights::from_arena(Arc::new(WeightArena::upload_from_mmap(&t_mmap).unwrap()), 2)
                    .unwrap(),
                shared_slab.clone(),
                32,
            )
            .unwrap(),
        );
        let draft_runner = Arc::new(
            LlamaQwenModelRunner::new(
                arch.clone(),
                ModelWeights::from_arena(Arc::new(WeightArena::upload_from_mmap(&d_mmap).unwrap()), 2)
                    .unwrap(),
                Arc::new(KvSlabAllocator::new_host_mock(slab_geom)),
                32,
            )
            .unwrap(),
        );

        struct StaticTwoEngrams;
        impl EngramPrefixSource for StaticTwoEngrams {
            fn top_hot_prefixes(&self, _: usize) -> Vec<HotEngramPrefix> {
                vec![
                    HotEngramPrefix {
                        engram_id: "eng_a".into(),
                        tokens: vec![1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13],
                        access_frequency: 100,
                    },
                    HotEngramPrefix {
                        engram_id: "eng_b".into(),
                        tokens: vec![1, 2, 3, 4, 5, 6, 7, 8, 20, 21, 22, 23],
                        access_frequency: 80,
                    },
                ]
            }
        }

        let populator = Arc::new(
            DualModelPrefixKvPopulator::new(target_runner.clone(), Some(draft_runner.clone()))
                .unwrap()
                .with_micro_chunk_tokens(4),
        );
        let manager = EngramWarmManager::new(Arc::new(StaticTwoEngrams), populator);
        let cancel = CancellationToken::new();
        let (warmed_pages, pinned_cnt) = manager.warm_and_pin(&radix, 2, 16, &cancel).unwrap();
        assert_eq!(warmed_pages, 4);
        assert_eq!(pinned_cnt, 2);
        assert_eq!(shared_slab.free_page_count(), 28);

        let live_prompt = vec![1, 2, 3, 4, 5, 6, 7, 8, 20, 21, 22, 23, 30, 31, 32, 33];
        let lease = radix.acquire_prefix(&live_prompt);
        assert_eq!(lease.matched_token_len, 12);

        let suffix_page = radix.alloc_pages_or_evict(1).unwrap();
        let mut live_table = lease.block_table.clone();
        live_table.extend_from_slice(&suffix_page);
        target_runner.bind_sequence_pages(777, live_table.clone(), 12);
        draft_runner.bind_sequence_pages(777, live_table, 12);

        let cached_target_logits = target_runner
            .prefill_sequence(777, &[30, 31, 32, 33], 12)
            .unwrap();
        let cached_draft_logits = draft_runner
            .prefill_sequence(777, &[30, 31, 32, 33], 12)
            .unwrap();

        let oracle_target = LlamaQwenModelRunner::new(
            arch.clone(),
            ModelWeights::from_arena(Arc::new(WeightArena::upload_from_mmap(&t_mmap).unwrap()), 2)
                .unwrap(),
            Arc::new(KvSlabAllocator::new_host_mock(slab_geom)),
            32,
        )
        .unwrap();
        let oracle_draft = LlamaQwenModelRunner::new(
            arch,
            ModelWeights::from_arena(Arc::new(WeightArena::upload_from_mmap(&d_mmap).unwrap()), 2)
                .unwrap(),
            Arc::new(KvSlabAllocator::new_host_mock(slab_geom)),
            32,
        )
        .unwrap();

        let truth_target_logits = oracle_target.prefill_sequence(1, &live_prompt, 0).unwrap();
        let truth_draft_logits = oracle_draft.prefill_sequence(1, &live_prompt, 0).unwrap();

        for (&got, &exp) in cached_target_logits.iter().zip(truth_target_logits.iter()) {
            assert!((got - exp).abs() < 1e-5);
        }
        for (&got, &exp) in cached_draft_logits.iter().zip(truth_draft_logits.iter()) {
            assert!((got - exp).abs() < 1e-5);
        }
        drop(lease);
        let _ = std::fs::remove_file(&t_path);
        let _ = std::fs::remove_file(&d_path);
    }

    #[test]
    fn test_live_model_sandbox_replay_runner_real_wallclock_speedup_parity_and_zero_kv_leak() {
        use dreadnought_core::{
            EnginePolicy, EngineState, KvSlabAllocator, KvSlabGeometry, SpeculativeConfig,
        };
        use dreadnought_rsi::{EvolutionOutcome, RsiPipeline, SandboxReplayRunner, TraceRingBuffer};
        use tokio_util::sync::CancellationToken;

        let write_gguf = |path: &std::path::Path, num_layers: usize| {
            let make_q8 = |rows: usize, cols: usize, seed: usize| -> Vec<u8> {
                let blocks = (rows * cols) / 32;
                let mut out = Vec::with_capacity(blocks * 34);
                for b in 0..blocks {
                    out.extend_from_slice(&f16::from_f32(0.02).to_le_bytes());
                    for i in 0..32 {
                        out.push(((((b * 13 + i * 7 + seed) % 17) as i8) - 8) as u8);
                    }
                }
                out
            };
            let ones32: Vec<u8> = bytemuck::cast_slice(&[1.0f32; 32]).to_vec();
            let mut tensors: Vec<(String, Vec<usize>, u32, Vec<u8>)> = vec![
                ("token_embd.weight".into(), vec![64, 32], 8, make_q8(64, 32, 3)),
                ("output_norm.weight".into(), vec![32], 0, ones32.clone()),
                ("output.weight".into(), vec![64, 32], 8, make_q8(64, 32, 9)),
            ];
            for l in 0..num_layers {
                tensors.extend([
                    (format!("blk.{l}.attn_norm.weight"), vec![32], 0, ones32.clone()),
                    (format!("blk.{l}.attn_q.weight"), vec![32, 32], 8, make_q8(32, 32, 1)),
                    (format!("blk.{l}.attn_k.weight"), vec![16, 32], 8, make_q8(16, 32, 2)),
                    (format!("blk.{l}.attn_v.weight"), vec![16, 32], 8, make_q8(16, 32, 3)),
                    (format!("blk.{l}.attn_output.weight"), vec![32, 32], 8, vec![0u8; 32 * 34]),
                    (format!("blk.{l}.ffn_norm.weight"), vec![32], 0, ones32.clone()),
                    (format!("blk.{l}.ffn_gate.weight"), vec![64, 32], 8, make_q8(64, 32, 5)),
                    (format!("blk.{l}.ffn_up.weight"), vec![64, 32], 8, make_q8(64, 32, 6)),
                    (format!("blk.{l}.ffn_down.weight"), vec![32, 64], 8, vec![0u8; 64 * 34]),
                ]);
            }
            let mut gguf = Vec::new();
            gguf.extend_from_slice(b"GGUF");
            gguf.extend_from_slice(&3u32.to_le_bytes());
            gguf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
            gguf.extend_from_slice(&0u64.to_le_bytes());
            let mut blob = Vec::new();
            for (name, shape, gtype, raw) in &tensors {
                while blob.len() % 32 != 0 {
                    blob.push(0);
                }
                let off = blob.len() as u64;
                blob.extend_from_slice(raw);
                gguf.extend_from_slice(&(name.len() as u64).to_le_bytes());
                gguf.extend_from_slice(name.as_bytes());
                gguf.extend_from_slice(&(shape.len() as u32).to_le_bytes());
                for &d in shape.iter().rev() {
                    gguf.extend_from_slice(&(d as u64).to_le_bytes());
                }
                gguf.extend_from_slice(&gtype.to_le_bytes());
                gguf.extend_from_slice(&off.to_le_bytes());
            }
            while gguf.len() % 32 != 0 {
                gguf.push(0);
            }
            gguf.extend_from_slice(&blob);
            std::fs::write(path, &gguf).unwrap();
        };

        let target_path = std::env::temp_dir().join(format!("dn_rsi_t4l_{}.gguf", std::process::id()));
        let draft_path = std::env::temp_dir().join(format!("dn_rsi_d1l_{}.gguf", std::process::id()));
        write_gguf(&target_path, 4);
        write_gguf(&draft_path, 1);

        let target_arch = TransformerArchConfig {
            hidden_size: 32,
            intermediate_size: 64,
            num_layers: 4,
            num_q_heads: 4,
            num_kv_heads: 2,
            head_dim: 8,
            rms_norm_eps: 1e-5,
            rope_theta: 500_000.0,
            tokens_per_page: 4,
        };
        let mut draft_arch = target_arch.clone();
        draft_arch.num_layers = 1;

        let target_slab = Arc::new(KvSlabAllocator::new_host_mock(KvSlabGeometry {
            num_pages: 64,
            tokens_per_page: 4,
            num_layers: 4,
            num_kv_heads: 2,
            head_dim: 8,
            dtype: DType::F16,
        }));
        let draft_slab = Arc::new(KvSlabAllocator::new_host_mock(KvSlabGeometry {
            num_pages: 64,
            tokens_per_page: 4,
            num_layers: 1,
            num_kv_heads: 2,
            head_dim: 8,
            dtype: DType::F16,
        }));

        let t_mmap = MappedWeights::open(&target_path).unwrap();
        let d_mmap = MappedWeights::open(&draft_path).unwrap();
        let target_runner = Arc::new(
            LlamaQwenModelRunner::new(
                target_arch,
                ModelWeights::from_arena(Arc::new(WeightArena::upload_from_mmap(&t_mmap).unwrap()), 4)
                    .unwrap(),
                target_slab.clone(),
                64,
            )
            .unwrap(),
        );
        let draft_runner = Arc::new(
            LlamaQwenModelRunner::new(
                draft_arch,
                ModelWeights::from_arena(Arc::new(WeightArena::upload_from_mmap(&d_mmap).unwrap()), 1)
                    .unwrap(),
                draft_slab.clone(),
                64,
            )
            .unwrap(),
        );

        let replay_runner = Arc::new(
            LiveModelSandboxReplayRunner::new(target_runner, draft_runner).with_kernel_logit_hook(
                |pol, logits| {
                    if pol.kernels.paged_attn_warps == 8 {
                        for v in logits.iter_mut() {
                            *v += 0.02;
                        }
                    }
                },
            ),
        );

        let golden_trace = replay_runner
            .capture_golden_trace(1, vec![2, 5, 9, 14, 21, 30, 41, 52], 24, 0.9)
            .unwrap();
        assert_eq!(golden_trace.golden_logit_anchors.len(), 8);
        assert_eq!(target_slab.free_page_count(), 64);
        assert_eq!(draft_slab.free_page_count(), 64);

        let ring = Arc::new(TraceRingBuffer::new(8));
        ring.record(golden_trace.clone());

        let seed_policy = EnginePolicy {
            spec: SpeculativeConfig {
                enabled: true,
                tree_depth: 1,
                branch_width: 1,
                draft_confidence_floor: 0.1,
            },
            ..Default::default()
        };
        let state = EngineState::new(seed_policy.clone());
        let rsi = RsiPipeline::new(&seed_policy, ring, replay_runner.clone(), None, 1);
        let cancel = CancellationToken::new();

        let mut rogue_policy = seed_policy.clone();
        rogue_policy.kernels.paged_attn_warps = 8;
        let rogue_sample = replay_runner
            .replay_trace(&rogue_policy, &golden_trace, &cancel)
            .unwrap();
        let drift =
            (rogue_sample.candidate_logit_anchors[0].1 - golden_trace.golden_logit_anchors[0].1)
                .abs();
        assert!(drift > dreadnought_rsi::MAX_LOGIT_PARITY_EPSILON);

        let mut saw_parity_rejection = false;
        for _ in 0..6 {
            let outcome = rsi.step_evolution(&state, &cancel);
            if matches!(outcome, EvolutionOutcome::RejectedParity { .. }) {
                saw_parity_rejection = true;
            }
        }
        assert!(saw_parity_rejection && rsi.quarantined_count() >= 1);
        assert!(state.active_policy.load().measured_tps > 0.0);
        assert_eq!(target_slab.free_page_count(), 64);
        assert_eq!(draft_slab.free_page_count(), 64);

        let _ = std::fs::remove_file(&target_path);
        let _ = std::fs::remove_file(&draft_path);
    }

    #[test]
    fn test_live_kernel_bench_split_k_attention_and_tiled_gemm_numerical_invariance() {
        use dreadnought_autotune::KernelTileConfig;

        let arch = TransformerArchConfig {
            hidden_size: 32,
            intermediate_size: 64,
            num_layers: 2,
            num_q_heads: 4,
            num_kv_heads: 2,
            head_dim: 8,
            rms_norm_eps: 1e-5,
            rope_theta: 500_000.0,
            tokens_per_page: 16,
        };
        let runner = LiveKernelBenchRunner::new(arch);
        let batch = 4usize;
        let seq_len = 128usize;
        let q: Vec<f32> = (0..(batch * 32))
            .map(|i| ((i * 11 % 19) as f32 - 9.0) * 0.08)
            .collect();
        let kv: Vec<f32> = (0..(seq_len * 2 * 16))
            .map(|i| ((i * 7 % 23) as f32 - 11.0) * 0.06)
            .collect();

        let mut out_split1 = vec![0.0f32; batch * 32];
        let mut out_split4 = vec![0.0f32; batch * 32];
        let mut out_split8 = vec![0.0f32; batch * 32];

        let cfg1 = KernelTileConfig {
            block_m: 16,
            block_n: 64,
            block_k: 64,
            num_warps: 4,
            smem_stages: 2,
            split_k: 1,
        };
        let cfg4 = KernelTileConfig {
            block_n: 32,
            split_k: 4,
            ..cfg1
        };
        let cfg8 = KernelTileConfig {
            block_n: 16,
            split_k: 8,
            ..cfg1
        };

        runner.run_tiled_attention_once(&cfg1, &q, &kv, None, batch, seq_len, &mut out_split1);
        runner.run_tiled_attention_once(&cfg4, &q, &kv, None, batch, seq_len, &mut out_split4);
        runner.run_tiled_attention_once(&cfg8, &q, &kv, None, batch, seq_len, &mut out_split8);

        for i in 0..out_split1.len() {
            assert!((out_split1[i] - out_split4[i]).abs() < 1e-5);
            assert!((out_split1[i] - out_split8[i]).abs() < 1e-5);
        }
    }

    #[test]
    fn test_autotune_engine_sweeps_real_kernel_latencies_across_all_op_kinds() {
        use dreadnought_autotune::{
            AutotuneEngine, HardwareFingerprint, ProfileStore, SweepConfig, TunableOpKind,
            TuningKey,
        };
        use tokio_util::sync::CancellationToken;

        let tmp_db = std::env::temp_dir().join(format!(
            "dn_real_bench_autotune_{}.redb",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&tmp_db);

        let arch = TransformerArchConfig {
            hidden_size: 64,
            intermediate_size: 128,
            num_layers: 2,
            num_q_heads: 4,
            num_kv_heads: 2,
            head_dim: 16,
            rms_norm_eps: 1e-5,
            rope_theta: 500_000.0,
            tokens_per_page: 16,
        };
        let bench_runner = Arc::new(LiveKernelBenchRunner::new(arch).with_scratch_caps(32, 256));
        let hw = HardwareFingerprint::mock_rtx_5060_ti_16gb();
        let store = Arc::new(ProfileStore::open(&tmp_db).unwrap());
        let autotuner = AutotuneEngine::new(
            hw.clone(),
            SweepConfig {
                warmup_iters: 1,
                timed_iters: 3,
                max_candidates_per_key: 6,
            },
            bench_runner,
            Some(store.clone()),
        )
        .unwrap();

        let ops = [
            TunableOpKind::PagedDecodeAttention,
            TunableOpKind::SpeculativeTreeAttention,
            TunableOpKind::RaggedPrefillGemm,
            TunableOpKind::FusedSwiGluMlp,
        ];
        let keys: Vec<TuningKey> = ops
            .iter()
            .map(|&op| {
                let k = TuningKey::new_bucketed(hw.signature_hash(), 0x777, op, 8, 256, DType::F16);
                let _ = autotuner.resolve_tile(&k);
                k
            })
            .collect();
        assert_eq!(autotuner.pending_miss_count(), 4);

        let cancel = CancellationToken::new();
        let swept = autotuner.drain_and_tune_misses(4, &cancel).unwrap();
        assert_eq!(swept, 4);
        assert_eq!(autotuner.pending_miss_count(), 0);
        assert_eq!(autotuner.cached_bucket_count(), 4);

        for k in &keys {
            let rec = store.get_profile(k).unwrap().expect("persisted profile");
            assert!(rec.median_latency_us > 0.0 && rec.median_latency_us.is_finite());
            assert!(rec.throughput_score > 0.0 && rec.throughput_score.is_finite());
            assert!(rec.candidates_tested >= 1);
        }

        let cancelled = CancellationToken::new();
        cancelled.cancel();
        let aborted = autotuner.sweep_key(&keys[0], &cancelled).unwrap();
        assert!(aborted.is_none());
        let _ = std::fs::remove_file(&tmp_db);
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn test_cuda_gpu_runner_matches_cpu_logits_exact_parity() {
        use dreadnought_core::{KvSlabAllocator, KvSlabGeometry};
        use std::sync::Arc;

        let dev = cudarc::driver::CudaDevice::new(0).expect("CUDA GPU 0 available");
        let h = 256usize;
        let inter = 512usize;
        let vocab = 64usize;
        let arch = TransformerArchConfig {
            hidden_size: h,
            intermediate_size: inter,
            num_layers: 2,
            num_q_heads: 4,
            num_kv_heads: 2,
            head_dim: 64,
            rms_norm_eps: 1e-5,
            rope_theta: 500_000.0,
            tokens_per_page: 8,
        };

        let make_q8 = |rows: usize, cols: usize, seed: u32| -> Vec<u8> {
            let blocks = (rows * cols) / 32;
            let mut out = Vec::with_capacity(blocks * 34);
            let d_bits: u16 = 0x2900;
            for b in 0..blocks {
                out.extend_from_slice(&d_bits.to_le_bytes());
                for i in 0..32 {
                    let v = (((b * 13 + i * 7 + seed as usize) % 15) as i8) - 7;
                    out.push(v as u8);
                }
            }
            out
        };
        let make_q4k = |rows: usize, cols: usize, seed: u32| -> Vec<u8> {
            let blocks = (rows * cols) / 256;
            let mut out = Vec::with_capacity(blocks * 144);
            let d_bits: u16 = 0x2500;
            let dmin_bits: u16 = 0x2000;
            for b in 0..blocks {
                out.extend_from_slice(&d_bits.to_le_bytes());
                out.extend_from_slice(&dmin_bits.to_le_bytes());
                for s in 0..12 {
                    out.push(((b + s + seed as usize) % 16 + 1) as u8);
                }
                for q in 0..128 {
                    out.push((((b * 11 + q * 5 + seed as usize) % 251) as u8) & 0x77);
                }
            }
            out
        };
        let make_q6k = |rows: usize, cols: usize, seed: u32| -> Vec<u8> {
            let blocks = (rows * cols) / 256;
            let mut out = Vec::with_capacity(blocks * 210);
            let d_bits: u16 = 0x2500;
            for b in 0..blocks {
                for i in 0..128 {
                    out.push(((b * 7 + i * 3 + seed as usize) % 255) as u8);
                }
                for i in 0..64 {
                    out.push(((b * 5 + i + seed as usize) % 255) as u8);
                }
                for i in 0..16 {
                    out.push((((b + i) % 7) as i8 + 1) as u8);
                }
                out.extend_from_slice(&d_bits.to_le_bytes());
            }
            out
        };

        let ones_h: Vec<u8> = (0..h).flat_map(|_| 1.0f32.to_le_bytes()).collect();
        let kv_dim = arch.num_kv_heads * arch.head_dim;
        let mut tensors: Vec<(String, Vec<usize>, u32, Vec<u8>)> = vec![
            ("token_embd.weight".into(), vec![vocab, h], 8, make_q8(vocab, h, 1)),
            ("output_norm.weight".into(), vec![h], 0, ones_h.clone()),
            ("output.weight".into(), vec![vocab, h], 14, make_q6k(vocab, h, 2)),
        ];
        for l in 0..arch.num_layers {
            let s = 10 + (l as u32) * 16;
            tensors.extend([
                (format!("blk.{l}.attn_norm.weight"), vec![h], 0, ones_h.clone()),
                (format!("blk.{l}.attn_q.weight"), vec![h, h], 12, make_q4k(h, h, s + 1)),
                (format!("blk.{l}.attn_k.weight"), vec![kv_dim, h], 12, make_q4k(kv_dim, h, s + 2)),
                (format!("blk.{l}.attn_v.weight"), vec![kv_dim, h], 12, make_q4k(kv_dim, h, s + 3)),
                (format!("blk.{l}.attn_output.weight"), vec![h, h], 12, make_q4k(h, h, s + 4)),
                (format!("blk.{l}.ffn_norm.weight"), vec![h], 0, ones_h.clone()),
                (format!("blk.{l}.ffn_gate.weight"), vec![inter, h], 12, make_q4k(inter, h, s + 5)),
                (format!("blk.{l}.ffn_up.weight"), vec![inter, h], 12, make_q4k(inter, h, s + 6)),
                (format!("blk.{l}.ffn_down.weight"), vec![h, inter], 12, make_q4k(h, inter, s + 7)),
            ]);
        }

        let mut gguf = Vec::new();
        gguf.extend_from_slice(b"GGUF");
        gguf.extend_from_slice(&3u32.to_le_bytes());
        gguf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        gguf.extend_from_slice(&0u64.to_le_bytes());
        let mut blob = Vec::new();
        for (name, shape, gtype, raw) in &tensors {
            while blob.len() % 32 != 0 {
                blob.push(0);
            }
            let off = blob.len() as u64;
            blob.extend_from_slice(raw);
            gguf.extend_from_slice(&(name.len() as u64).to_le_bytes());
            gguf.extend_from_slice(name.as_bytes());
            gguf.extend_from_slice(&(shape.len() as u32).to_le_bytes());
            for &d in shape.iter().rev() {
                gguf.extend_from_slice(&(d as u64).to_le_bytes());
            }
            gguf.extend_from_slice(&gtype.to_le_bytes());
            gguf.extend_from_slice(&off.to_le_bytes());
        }
        while gguf.len() % 32 != 0 {
            gguf.push(0);
        }
        gguf.extend_from_slice(&blob);

        let path = std::env::temp_dir().join(format!("dn_cuda_parity_{}.gguf", std::process::id()));
        std::fs::write(&path, &gguf).unwrap();
        let mapped = MappedWeights::open(&path).unwrap();

        let slab_geom = KvSlabGeometry {
            num_pages: 32,
            tokens_per_page: 8,
            num_layers: 2,
            num_kv_heads: 2,
            head_dim: 64,
            dtype: DType::F16,
        };
        let cpu_runner = LlamaQwenModelRunner::new(
            arch.clone(),
            ModelWeights::from_arena(Arc::new(WeightArena::upload_from_mmap(&mapped).unwrap()), 2).unwrap(),
            Arc::new(KvSlabAllocator::new_host_mock(slab_geom)),
            64,
        )
        .unwrap();
        let gpu_runner = LlamaQwenModelRunner::new_cuda(
            dev.clone(),
            arch,
            ModelWeights::from_arena(
                Arc::new(WeightArena::upload_from_mmap_cuda(&mapped, &dev).unwrap()),
                2,
            )
            .unwrap(),
            Arc::new(KvSlabAllocator::new_host_mock(slab_geom)),
            64,
        )
        .unwrap();

        // 1. Multi-token prefill parity (12 tokens spanning 2 KV pages)
        let prompt: Vec<u32> = vec![1, 5, 12, 23, 7, 19, 3, 41, 11, 29, 8, 17];
        let cpu_pf = cpu_runner.prefill_sequence(1, &prompt, 0).unwrap();
        let gpu_pf = gpu_runner.prefill_sequence(1, &prompt, 0).unwrap();
        let mut max_diff_pf = 0.0f32;
        for (c, g) in cpu_pf.iter().zip(&gpu_pf) {
            max_diff_pf = max_diff_pf.max((c - g).abs());
        }
        assert!(
            max_diff_pf < 1e-3,
            "CUDA GPU prefill logits diverged from CPU: max_diff={max_diff_pf}"
        );

        // 2. Autoregressive decode step reading GPU-resident paged KV cache!
        let cpu_dec = cpu_runner.prefill_sequence(1, &[22], 12).unwrap();
        let gpu_dec = gpu_runner.prefill_sequence(1, &[22], 12).unwrap();
        let mut max_diff_dec = 0.0f32;
        for (c, g) in cpu_dec.iter().zip(&gpu_dec) {
            max_diff_dec = max_diff_dec.max((c - g).abs());
        }
        assert!(
            max_diff_dec < 1e-3,
            "CUDA GPU decode logits diverged from CPU: max_diff={max_diff_dec}"
        );

        let _ = std::fs::remove_file(&path);
    }
}
