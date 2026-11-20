pub mod error;
pub mod policy;
pub mod slab;
pub mod tensor;
pub mod tokenizer;
pub mod weights;

pub use error::{DreadnoughtError, Result};
pub use policy::{EnginePolicy, EngineState, KernelDispatchConfig, SpeculativeConfig};
pub use slab::{BlockTable, KvSlabAllocator, KvSlabGeometry, PageId, PageRelocation};
pub use tensor::{DType, DeviceSliceView, Shape};
pub use tokenizer::{
    GgufTokenizer, IncrementalUtf8Decoder, TokenizerCodec, TokenizerModelKind,
};
pub use weights::{
    align_up, ContainerFormat, MappedWeights, MetadataValue, TensorDescriptor,
};

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    fn test_geometry(num_pages: usize) -> KvSlabGeometry {
        KvSlabGeometry {
            num_pages,
            tokens_per_page: 16,
            num_layers: 28,
            num_kv_heads: 4,
            head_dim: 128,
            dtype: DType::F16,
        }
    }

    #[test]
    fn test_slab_alloc_retain_release_and_reuse() {
        let slab = KvSlabAllocator::new_host_mock(test_geometry(8));
        assert_eq!(slab.free_page_count(), 8);

        let pages = slab.alloc_pages(3).unwrap();
        assert_eq!(pages.as_slice(), &[PageId(0), PageId(1), PageId(2)]);
        assert_eq!(slab.free_page_count(), 5);

        assert_eq!(slab.retain_page(PageId(1)).unwrap(), 2);
        assert!(!slab.release_page(PageId(1)).unwrap());
        assert!(slab.release_page(PageId(1)).unwrap());
        assert_eq!(slab.free_page_count(), 6);

        let reclaimed = slab.alloc_pages(1).unwrap();
        assert_eq!(reclaimed.as_slice(), &[PageId(1)]);
    }

    #[test]
    fn test_warden_compaction_coalesces_holes() {
        let slab = KvSlabAllocator::new_host_mock(test_geometry(6));
        let pages = slab.alloc_pages(5).unwrap(); // 0, 1, 2, 3, 4

        slab.release_page(pages[0]).unwrap();
        slab.release_page(pages[2]).unwrap();

        let moves = slab.plan_compaction(4);
        assert_eq!(moves.len(), 2);
        assert_eq!(moves[0].src_page, PageId(4));
        assert_eq!(moves[0].dst_page, PageId(0));
        assert_eq!(moves[1].src_page, PageId(3));
        assert_eq!(moves[1].dst_page, PageId(2));

        let next = slab.alloc_pages(1).unwrap();
        assert_eq!(next.as_slice(), &[PageId(3)]);
    }

    #[test]
    fn test_gguf_q6_k_and_q4_k_storage_sizes() {
        assert_eq!(DType::Q8_0.storage_bytes_for_numel(32), Some(34));
        assert_eq!(DType::Q2K.storage_bytes_for_numel(256), Some(84));
        assert_eq!(DType::Q3K.storage_bytes_for_numel(256), Some(110));
        assert_eq!(DType::Q4KM.storage_bytes_for_numel(256), Some(144));
        assert_eq!(DType::Q5K.storage_bytes_for_numel(256), Some(176));
        assert_eq!(DType::Q6K.storage_bytes_for_numel(256), Some(210));
        assert_eq!(DType::IQ1S.storage_bytes_for_numel(256), Some(50));
        assert_eq!(DType::IQ1M.storage_bytes_for_numel(256), Some(56));
        assert_eq!(DType::IQ2XXS.storage_bytes_for_numel(256), Some(66));
        assert_eq!(DType::IQ2XS.storage_bytes_for_numel(256), Some(74));
        assert_eq!(DType::IQ2S.storage_bytes_for_numel(256), Some(82));
        assert_eq!(DType::IQ3XXS.storage_bytes_for_numel(256), Some(98));
        assert_eq!(DType::IQ3S.storage_bytes_for_numel(256), Some(110));
        assert_eq!(DType::IQ4XS.storage_bytes_for_numel(256), Some(136));
        assert_eq!(DType::Q6K.storage_bytes_for_numel(100), None);
    }

    #[test]
    fn test_gguf_gpt2_bpe_merges_special_tags_and_utf8_emoji_roundtrip() {
        let (byte_to_char, _) = tokenizer::build_gpt2_byte_maps();
        let mut vocab: Vec<String> = (0..256).map(|b| byte_to_char[b].to_string()).collect();
        let mut token_types: Vec<i32> = vec![1; 256];

        let g = byte_to_char[b' ' as usize];
        let ordered_vocab_additions = [
            "Dr".to_string(),           // 256
            "ea".to_string(),           // 257
            "Drea".to_string(),         // 258
            "dn".to_string(),           // 259
            "Dreadn".to_string(),       // 260
            format!("{g}A"),            // 261
            format!("{g}AI"),           // 262
            "<|im_start|>".to_string(), // 263 (CONTROL = 3)
            "<|im_end|>".to_string(),   // 264 (CONTROL = 3)
        ];
        for (idx, s) in ordered_vocab_additions.iter().enumerate() {
            vocab.push(s.clone());
            token_types.push(if idx >= 7 { 3 } else { 1 });
        }

        let merges: Vec<String> = vec![
            "D r".into(),
            "e a".into(),
            "Dr ea".into(),
            "d n".into(),
            "Drea dn".into(),
            format!("{g} A"),
            format!("{g}A I"),
        ];

        let tmp = std::env::temp_dir().join(format!("dn_bpe_test_{}.gguf", std::process::id()));
        let mut gguf = Vec::new();
        gguf.extend_from_slice(b"GGUF");
        gguf.extend_from_slice(&3u32.to_le_bytes());
        gguf.extend_from_slice(&0u64.to_le_bytes());
        gguf.extend_from_slice(&5u64.to_le_bytes());

        let write_str = |buf: &mut Vec<u8>, s: &str| {
            buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
            buf.extend_from_slice(s.as_bytes());
        };

        write_str(&mut gguf, "tokenizer.ggml.model");
        gguf.extend_from_slice(&8u32.to_le_bytes());
        write_str(&mut gguf, "gpt2");

        write_str(&mut gguf, "tokenizer.ggml.tokens");
        gguf.extend_from_slice(&9u32.to_le_bytes());
        gguf.extend_from_slice(&8u32.to_le_bytes());
        gguf.extend_from_slice(&(vocab.len() as u64).to_le_bytes());
        for t in &vocab {
            write_str(&mut gguf, t);
        }

        write_str(&mut gguf, "tokenizer.ggml.token_type");
        gguf.extend_from_slice(&9u32.to_le_bytes());
        gguf.extend_from_slice(&5u32.to_le_bytes());
        gguf.extend_from_slice(&(token_types.len() as u64).to_le_bytes());
        for &tt in &token_types {
            gguf.extend_from_slice(&tt.to_le_bytes());
        }

        write_str(&mut gguf, "tokenizer.ggml.merges");
        gguf.extend_from_slice(&9u32.to_le_bytes());
        gguf.extend_from_slice(&8u32.to_le_bytes());
        gguf.extend_from_slice(&(merges.len() as u64).to_le_bytes());
        for m in &merges {
            write_str(&mut gguf, m);
        }

        write_str(&mut gguf, "tokenizer.ggml.eos_token_id");
        gguf.extend_from_slice(&4u32.to_le_bytes());
        gguf.extend_from_slice(&264u32.to_le_bytes());

        std::fs::write(&tmp, &gguf).unwrap();
        let mapped = MappedWeights::open(&tmp).unwrap();
        let tok = GgufTokenizer::from_gguf(&mapped).unwrap();

        assert_eq!(tok.vocab_size(), 265);
        assert_eq!(tok.eos_token_id(), Some(264));

        let prompt = "<|im_start|>Dreadn AI 🔥!<|im_end|>";
        let ids = tok.encode(prompt);
        assert_eq!(ids[0], 263);
        assert_eq!(ids[1], 260);
        assert_eq!(ids[2], 262);
        assert_eq!(*ids.last().unwrap(), 264);

        assert_eq!(tok.decode(&ids), "Dreadn AI 🔥!");
        assert_eq!(tok.decode_with_options(&ids, false), prompt);

        let _ = std::fs::remove_file(&tmp);
    }

    struct RawByteTestCodec;
    impl TokenizerCodec for RawByteTestCodec {
        fn encode(&self, text: &str) -> Vec<u32> {
            text.as_bytes().iter().map(|&b| b as u32).collect()
        }
        fn decode(&self, tokens: &[u32]) -> String {
            let b: Vec<u8> = tokens.iter().map(|&t| t as u8).collect();
            String::from_utf8_lossy(&b).into_owned()
        }
        fn decode_to_bytes(&self, tokens: &[u32], _skip_special: bool, out: &mut Vec<u8>) {
            out.extend(tokens.iter().map(|&t| t as u8));
        }
        fn vocab_size(&self) -> usize {
            256
        }
    }

    #[test]
    fn test_incremental_utf8_decoder_never_emits_ufffd_on_split_multibyte_chunks() {
        let target = "Café — 🚀🔥 ok!";
        let byte_tokens: Vec<u32> = target.as_bytes().iter().map(|&b| b as u32).collect();

        let mut dec_single = IncrementalUtf8Decoder::new(Arc::new(RawByteTestCodec));
        let mut reconstructed = String::new();
        for &tok in &byte_tokens {
            let piece = dec_single.push_tokens(&[tok]);
            assert!(
                !piece.contains(char::REPLACEMENT_CHARACTER),
                "Spurious U+FFFD emitted on split byte token {tok:#x}"
            );
            reconstructed.push_str(&piece);
        }
        reconstructed.push_str(&dec_single.finish());
        assert_eq!(reconstructed, target);

        let mut dec_spec = IncrementalUtf8Decoder::new(Arc::new(RawByteTestCodec));
        let mut spec_reconstructed = String::new();
        for chunk in byte_tokens.chunks(3) {
            let piece = dec_spec.push_tokens(chunk);
            assert!(!piece.contains(char::REPLACEMENT_CHARACTER));
            spec_reconstructed.push_str(&piece);
        }
        spec_reconstructed.push_str(&dec_spec.finish());
        assert_eq!(spec_reconstructed, target);
    }

    #[test]
    fn test_incremental_utf8_decoder_recovers_from_invalid_byte_and_flushes_truncated_eof() {
        let mut dec = IncrementalUtf8Decoder::new(Arc::new(RawByteTestCodec));
        let piece = dec.push_tokens(&[0x41, 0xFF, 0x42, 0xF0, 0x9F]);
        assert_eq!(piece, "A\u{FFFD}B");
        assert_eq!(dec.buffered_byte_count(), 2);

        let tail = dec.finish();
        assert_eq!(tail, "\u{FFFD}");
        assert_eq!(dec.buffered_byte_count(), 0);
    }
}
