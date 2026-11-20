pub mod batch;
pub mod fsm;
pub mod json_schema;
pub mod overlap;
pub mod request;
pub mod scheduler;

pub use batch::{BatchOutput, BatchPlan, SampledToken, ScheduledKind, SequenceSliceMeta};
pub use fsm::{CompressedFsm, FsmState, GrammarCursor, VocabBitmask};
pub use json_schema::{compile_json_schema_to_fsm, SchemaCompileError};
pub use overlap::{GpuBatchExecutor, OverlapRuntime};
pub use request::{
    FinishReason, InferenceRequest, SamplingParams, SeqId, SequenceStage, TokenDelta,
};
pub use scheduler::{ContinuousBatcher, SchedulerConfig};

#[cfg(test)]
mod tests {
    use super::*;
    use ahash::AHashMap;
    use crossbeam_channel::unbounded;
    use dreadnought_core::{
        DType, EnginePolicy, EngineState, KvSlabAllocator, KvSlabGeometry, TokenizerCodec,
    };
    use dreadnought_radix::RadixCache;
    use smallvec::smallvec;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;

    fn make_harness(prefill_chunk_tokens: usize) -> (RadixCache, Arc<EngineState>) {
        let geom = KvSlabGeometry {
            num_pages: 64,
            tokens_per_page: 4,
            num_layers: 4,
            num_kv_heads: 2,
            head_dim: 64,
            dtype: DType::F16,
        };
        let slab = Arc::new(KvSlabAllocator::new_host_mock(geom));
        let radix = RadixCache::new(slab);
        let mut policy = EnginePolicy::default();
        policy.kernels.prefill_chunk_tokens = prefill_chunk_tokens;
        let state = Arc::new(EngineState::new(policy));
        (radix, state)
    }

    struct MockBitmaskGpuExecutor {
        vocab_size: usize,
    }

    impl GpuBatchExecutor for MockBitmaskGpuExecutor {
        type InFlightTicket = BatchOutput;

        fn launch_async(
            &self,
            _slot_idx: usize,
            plan: &BatchPlan,
        ) -> dreadnought_core::Result<Self::InFlightTicket> {
            let mut sampled = Vec::new();
            for seq in &plan.sequences {
                if !seq.emits_sample {
                    continue;
                }
                let chosen = if let Some(row) = seq.bitmask_row {
                    let start = (row as usize) * plan.bitmask_stride_words;
                    let words = &plan.vocab_bitmask_words[start..start + plan.bitmask_stride_words];
                    (0..self.vocab_size as u32)
                        .find(|&tok| ((words[(tok as usize) >> 5] >> (tok & 31)) & 1) == 1)
                        .expect("at least one allowed token in bitmask")
                } else {
                    100 + (plan.step_id as u32)
                };
                sampled.push(SampledToken::single(seq.seq_id, chosen));
            }
            Ok(BatchOutput {
                step_id: plan.step_id,
                sampled,
            })
        }

        fn synchronize(
            &self,
            ticket: Self::InFlightTicket,
        ) -> dreadnought_core::Result<BatchOutput> {
            Ok(ticket)
        }
    }

    #[test]
    fn test_chunked_prefill_and_radix_cache_reuse() {
        let (radix, state) = make_harness(4);
        let cfg = SchedulerConfig {
            max_running_seqs: 8,
            max_batch_tokens: 16,
            vocab_size: 256,
        };
        let mut batcher = ContinuousBatcher::new(cfg, radix.clone(), state.clone());
        let mut plan = BatchPlan::with_capacity(8, 16, 8);
        let gpu = MockBitmaskGpuExecutor { vocab_size: 256 };

        let (tx1, rx1) = unbounded();
        batcher.enqueue(InferenceRequest {
            seq_id: 1,
            prompt_tokens: vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            sampling: SamplingParams {
                max_new_tokens: 2,
                temperature: 0.0,
                stop_token_ids: smallvec![],
            },
            grammar: None,
            response_tx: tx1,
        });

        batcher.build_next_batch(&mut plan).unwrap();
        assert_eq!(plan.input_tokens, vec![1, 2, 3, 4]);
        assert!(!plan.sequences[0].emits_sample);

        batcher.build_next_batch(&mut plan).unwrap();
        assert_eq!(plan.input_tokens, vec![5, 6, 7, 8]);
        assert!(!plan.sequences[0].emits_sample);

        batcher.build_next_batch(&mut plan).unwrap();
        assert_eq!(plan.input_tokens, vec![9, 10]);
        assert!(plan.sequences[0].emits_sample);
        let out3 = gpu.launch_async(0, &plan).unwrap();
        batcher.commit_batch_output(&out3).unwrap();

        batcher.build_next_batch(&mut plan).unwrap();
        assert_eq!(plan.sequences[0].kind, ScheduledKind::DecodeStep);
        let out4 = gpu.launch_async(1, &plan).unwrap();
        batcher.commit_batch_output(&out4).unwrap();

        let deltas: Vec<_> = rx1.try_iter().collect();
        assert_eq!(deltas.len(), 2);
        assert_eq!(deltas[1].finish_reason, Some(FinishReason::MaxTokens));
        // 11 KV-computed tokens (10 prompt + 1st decode) / 4 tpp = 2 full cached pages (8 tokens)
        assert_eq!(radix.cached_page_count(), 2);

        let (tx2, _rx2) = unbounded();
        batcher.enqueue(InferenceRequest {
            seq_id: 2,
            prompt_tokens: vec![1, 2, 3, 4, 5, 6, 7, 8, 99, 100],
            sampling: SamplingParams {
                max_new_tokens: 1,
                ..Default::default()
            },
            grammar: None,
            response_tx: tx2,
        });
        batcher.build_next_batch(&mut plan).unwrap();
        assert_eq!(plan.input_tokens, vec![99, 100]);
    }

    #[test]
    fn test_fsm_bitmask_and_jump_forward_in_overlap_loop() {
        let (radix, state) = make_harness(16);
        let vocab_size = 128;

        let mut mask0 = VocabBitmask::new_all_blocked(vocab_size);
        mask0.allow_token(42);
        let mut trans0 = AHashMap::new();
        trans0.insert(42, 1);

        let fsm = Arc::new(CompressedFsm::new(
            vocab_size,
            0,
            vec![
                FsmState {
                    allowed_mask: mask0,
                    transitions: trans0,
                    jump_forward: None,
                    is_terminal: false,
                },
                FsmState {
                    allowed_mask: VocabBitmask::new_all_blocked(vocab_size),
                    transitions: AHashMap::new(),
                    jump_forward: Some((smallvec![50, 51], 2)),
                    is_terminal: false,
                },
                FsmState {
                    allowed_mask: VocabBitmask::new_all_blocked(vocab_size),
                    transitions: AHashMap::new(),
                    jump_forward: None,
                    is_terminal: true,
                },
            ],
        ));

        let (ing_tx, ing_rx) = unbounded();
        let (resp_tx, resp_rx) = unbounded();
        let shutdown = Arc::new(AtomicBool::new(false));
        let shutdown_clone = shutdown.clone();
        let cfg = SchedulerConfig {
            max_running_seqs: 4,
            max_batch_tokens: 32,
            vocab_size,
        };
        let mut runtime = OverlapRuntime::new(cfg, radix.clone(), state.clone(), ing_rx, shutdown_clone);
        let worker = std::thread::spawn(move || {
            let gpu = MockBitmaskGpuExecutor { vocab_size };
            runtime.run_loop(&gpu).unwrap();
        });

        ing_tx
            .send(InferenceRequest {
                seq_id: 77,
                prompt_tokens: vec![1, 2, 3, 4],
                sampling: SamplingParams {
                    max_new_tokens: 10,
                    ..Default::default()
                },
                grammar: Some(fsm),
                response_tx: resp_tx,
            })
            .unwrap();

        let delta = resp_rx.recv_timeout(std::time::Duration::from_secs(2)).unwrap();
        assert_eq!(delta.new_tokens.as_slice(), &[42, 50, 51]);
        assert_eq!(delta.finish_reason, Some(FinishReason::GrammarTerminal));

        shutdown.store(true, Ordering::Release);
        worker.join().unwrap();

        assert_eq!(
            radix.slab().free_page_count(),
            64 - radix.cached_page_count()
        );
    }

    struct AsciiPlusWordsTestCodec {
        words: Vec<String>,
    }

    impl AsciiPlusWordsTestCodec {
        fn new_with_subwords(subwords: &[&str]) -> Self {
            let mut words: Vec<String> = (0u8..=127u8).map(|b| (b as char).to_string()).collect();
            for &sw in subwords {
                words.push(sw.to_string());
            }
            Self { words }
        }
    }

    impl TokenizerCodec for AsciiPlusWordsTestCodec {
        fn encode(&self, text: &str) -> Vec<u32> {
            let mut out = Vec::new();
            let mut i = 0usize;
            while i < text.len() {
                let rest = &text[i..];
                let mut best_id = rest.as_bytes()[0] as u32;
                let mut best_len = 1usize;
                for (idx, w) in self.words.iter().enumerate().skip(128) {
                    if rest.starts_with(w.as_str()) && w.len() > best_len {
                        best_id = idx as u32;
                        best_len = w.len();
                    }
                }
                out.push(best_id);
                i += best_len;
            }
            out
        }

        fn decode(&self, tokens: &[u32]) -> String {
            let mut out = String::new();
            for &t in tokens {
                if let Some(w) = self.words.get(t as usize) {
                    out.push_str(w);
                }
            }
            out
        }

        fn decode_to_bytes(&self, tokens: &[u32], _skip_special: bool, out: &mut Vec<u8>) {
            for &t in tokens {
                if let Some(w) = self.words.get(t as usize) {
                    out.extend_from_slice(w.as_bytes());
                }
            }
        }

        fn vocab_size(&self) -> usize {
            self.words.len()
        }
    }

    #[test]
    fn test_json_schema_compiler_jump_forward_compression_and_end_to_end_valid_json() {
        let codec = AsciiPlusWordsTestCodec::new_with_subwords(&[
            "{\"tool\":\"",
            "search",
            "exec",
            "\",\"priority\":",
            "42",
            ",\"confirmed\":",
            "true",
            "false",
        ]);
        let schema = serde_json::json!({
            "type": "object",
            "properties": {
                "tool": { "enum": ["search", "exec"] },
                "priority": { "type": "integer" },
                "confirmed": { "type": "boolean" }
            },
            "required": ["tool", "priority", "confirmed"]
        });

        let fsm = compile_json_schema_to_fsm(&schema, &codec).unwrap();
        assert!(
            fsm.state(0).jump_forward.is_some(),
            "Expected root state 0 to compress deterministic prefix into jump_forward"
        );

        let (radix, state) = make_harness(64);
        let (ing_tx, ing_rx) = unbounded();
        let (resp_tx, resp_rx) = unbounded();
        let shutdown = Arc::new(AtomicBool::new(false));
        let shutdown_bg = shutdown.clone();
        let vocab_size = codec.vocab_size();
        let mut runtime = OverlapRuntime::new(
            SchedulerConfig {
                max_running_seqs: 4,
                max_batch_tokens: 64,
                vocab_size,
            },
            radix,
            state,
            ing_rx,
            shutdown_bg,
        );
        let worker = std::thread::spawn(move || {
            let gpu = MockBitmaskGpuExecutor { vocab_size };
            runtime.run_loop(&gpu).unwrap();
        });

        ing_tx
            .send(InferenceRequest {
                seq_id: 501,
                prompt_tokens: vec![65, 66, 67, 68],
                sampling: SamplingParams {
                    max_new_tokens: 64,
                    temperature: 0.0,
                    stop_token_ids: smallvec![],
                },
                grammar: Some(fsm),
                response_tx: resp_tx,
            })
            .unwrap();

        let mut all_emitted_tokens = Vec::new();
        let mut gpu_decode_steps = 0usize;
        let mut final_reason = None;
        while let Ok(delta) = resp_rx.recv_timeout(std::time::Duration::from_secs(2)) {
            all_emitted_tokens.extend_from_slice(&delta.new_tokens);
            gpu_decode_steps += 1;
            if delta.finish_reason.is_some() {
                final_reason = delta.finish_reason;
                break;
            }
        }
        shutdown.store(true, Ordering::Release);
        worker.join().unwrap();

        assert_eq!(final_reason, Some(FinishReason::GrammarTerminal));
        let generated_json_str = codec.decode(&all_emitted_tokens);
        let parsed: serde_json::Value = serde_json::from_str(&generated_json_str)
            .unwrap_or_else(|e| panic!("Generated invalid JSON `{generated_json_str}`: {e}"));
        assert!(matches!(parsed["tool"].as_str(), Some("exec" | "search")));
        assert!(parsed["priority"].is_number());
        assert!(parsed["confirmed"].is_boolean());
        assert!(
            gpu_decode_steps <= 8,
            "Jump-forward compression should emit keys in <= 8 steps, took {gpu_decode_steps} steps for `{generated_json_str}`"
        );
    }

    #[test]
    fn test_json_schema_compiler_supports_nested_arrays_and_optional_fields() {
        let codec = AsciiPlusWordsTestCodec::new_with_subwords(&["true"]);
        let schema = serde_json::json!({
            "type": "object",
            "properties": {
                "tags": { "type": "array", "items": { "enum": ["rust", "cuda"] } },
                "note": { "type": "string" }
            },
            "required": ["tags"]
        });
        let fsm = compile_json_schema_to_fsm(&schema, &codec).unwrap();
        let mut cursor = GrammarCursor::new(fsm);
        let mut transcript = Vec::new();
        transcript.extend(cursor.take_jump_forward());

        let full_target = "{\"tags\":[\"rust\",\"cuda\"]}";
        let already = codec.decode(&transcript);
        let target_suffix = full_target
            .strip_prefix(&already)
            .expect("jump_forward prefix must match valid JSON start");
        for tok in codec.encode(target_suffix) {
            if cursor.is_terminal() {
                break;
            }
            if cursor.current_mask().is_allowed(tok) {
                assert!(cursor.advance(tok));
                transcript.push(tok);
                let jumped = cursor.take_jump_forward();
                if !jumped.is_empty() {
                    transcript.extend(jumped);
                    if cursor.is_terminal() {
                        break;
                    }
                }
            }
        }
        assert!(cursor.is_terminal());
        let rendered = codec.decode(&transcript);
        let v: serde_json::Value = serde_json::from_str(&rendered).unwrap();
        assert_eq!(v["tags"], serde_json::json!(["rust", "cuda"]));
    }

    #[test]
    fn test_multi_token_speculative_emission_advances_kv_and_respects_stop_tokens() {
        let (radix, state) = make_harness(16);
        let cfg = SchedulerConfig {
            max_running_seqs: 4,
            max_batch_tokens: 16,
            vocab_size: 256,
        };
        let mut batcher = ContinuousBatcher::new(cfg, radix, state);
        let mut plan = BatchPlan::with_capacity(4, 16, 8);

        let (tx, rx) = unbounded();
        batcher.enqueue(InferenceRequest {
            seq_id: 42,
            prompt_tokens: vec![1, 2, 3],
            sampling: SamplingParams {
                max_new_tokens: 10,
                temperature: 0.0,
                stop_token_ids: smallvec![99],
            },
            grammar: None,
            response_tx: tx,
        });

        // 1. Prefill [1, 2, 3] -> emits first token 10
        batcher.build_next_batch(&mut plan).unwrap();
        assert_eq!(plan.input_tokens, vec![1, 2, 3]);
        batcher
            .commit_batch_output(&BatchOutput {
                step_id: plan.step_id,
                sampled: vec![SampledToken::single(42, 10)],
            })
            .unwrap();
        let d0 = rx.try_recv().unwrap();
        assert_eq!(d0.new_tokens.as_slice(), &[10]);
        assert_eq!(d0.finish_reason, None);

        // 2. Decode step with root=10 -> speculative engine emits 3 tokens [11, 12, 13]
        batcher.build_next_batch(&mut plan).unwrap();
        assert_eq!(plan.input_tokens, vec![10]);
        assert_eq!(plan.sequences[0].seq_kv_len, 4);
        batcher
            .commit_batch_output(&BatchOutput {
                step_id: plan.step_id,
                sampled: vec![SampledToken::from_emitted(42, &[11, 12, 13]).unwrap()],
            })
            .unwrap();
        let d1 = rx.try_recv().unwrap();
        assert_eq!(d1.new_tokens.as_slice(), &[11, 12, 13]);
        assert_eq!(d1.finish_reason, None);

        // 3. Next decode step MUST schedule ONLY the uncomputed bonus token 13 at pos 6 (seq_kv_len=7)
        batcher.build_next_batch(&mut plan).unwrap();
        assert_eq!(plan.input_tokens, vec![13]);
        assert_eq!(plan.positions, vec![6]);
        assert_eq!(plan.sequences[0].seq_kv_len, 7);

        // 4. Mid-emission stop token [14, 99, 15] must stop at 99 and NOT emit 15
        batcher
            .commit_batch_output(&BatchOutput {
                step_id: plan.step_id,
                sampled: vec![SampledToken::from_emitted(42, &[14, 99, 15]).unwrap()],
            })
            .unwrap();
        let d2 = rx.try_recv().unwrap();
        assert_eq!(d2.new_tokens.as_slice(), &[14, 99]);
        assert_eq!(d2.finish_reason, Some(FinishReason::StopToken));
    }
}
