//! End-to-end GPU runtime tests on RTX 5060 Ti (`sm_120a`): `Engine::plan`, multi-lane
//! concurrent generation, `/v1/decide` & cancellation, Qwen3.5 (GDN+KV) and Inkling2 (looped KV)
//! prefix-cache snapshot restoration, N-gram speculative decode + rollback, and causal scoring.

mod fixtures;

use std::fs;
use std::sync::{Arc, Mutex};

use fixtures::{unique_tmp, write_inkling2_artifact, write_q35_artifact};
use infernix_core::cuda::{CudaContext, CudaStream};
use infernix_models::load_options::LoadOptions;
use infernix_models::qwen3_5_forward::Qwen3_5Model;
use infernix_runtime::engine::Engine;
use infernix_runtime::sampling::log_softmax_row;
use infernix_runtime::types::{
    EngineOptions, FinishReason, GenerationRequest, KvCapacityPolicy, ScoreOptions,
    SpeculativeOptions, StopPolicy,
};

#[test]
fn engine_plan_multilane_prefix_speculative_and_causal_score_gpu() {
    let dir = unique_tmp("e2e");
    let q35_path = dir.join("q35.infernix");
    let ink_path = dir.join("ink.infernix");
    write_q35_artifact(&q35_path);
    write_inkling2_artifact(&ink_path);

    // 1. Engine::plan() with live CUDA VRAM & host RAM inspection.
    let mut plan_opts = EngineOptions {
        artifact_path: q35_path.clone(),
        kv_capacity: KvCapacityPolicy::explicit_capacity(256),
        ..EngineOptions::default()
    };
    let plan = Engine::plan(&q35_path, &plan_opts).unwrap();
    assert!(plan.fits, "plan failed: {:?}", plan.error);
    assert_eq!(plan.arch.as_deref(), Some("Qwen3_5ForCausalLM"));
    assert!(plan.gpu.total_bytes > 0 && plan.gpu.free_bytes > 0);
    assert!(plan.ram.total_bytes > 0);
    assert_eq!(plan.vram.kv_tokens, 256);

    // 2. Baseline single-lane engine vs 4-lane concurrent engine (+ decision + streaming + cancel).
    plan_opts.concurrency = 1;
    let eng1 = Engine::start(plan_opts.clone()).unwrap();
    let r_a1 = eng1
        .generate(GenerationRequest::greedy(vec![1, 5, 12, 9, 4], 6))
        .unwrap();
    let r_b1 = eng1
        .generate(GenerationRequest::greedy(vec![3, 7, 14, 19], 5))
        .unwrap();
    let r_dec1 = eng1
        .generate(GenerationRequest::greedy(vec![8, 2, 11], 4))
        .unwrap();

    // Verify FinishReason::Stop triggered on first occurrence of an EOS token or stop sequence.
    let target_eos = r_a1.tokens[2];
    let first_stop_idx = r_a1.tokens.iter().position(|&t| t == target_eos).unwrap();
    let mut stop_req = GenerationRequest::greedy(vec![1, 5, 12, 9, 4], 10);
    stop_req.stop = StopPolicy {
        eos_tokens: vec![target_eos],
        stop_sequences: Vec::new(),
        ignore_eos: false,
    };
    let stop_res = eng1.generate(stop_req).unwrap();
    assert_eq!(stop_res.finish_reason, FinishReason::Stop);
    assert_eq!(stop_res.tokens, r_a1.tokens[..=first_stop_idx]);

    // Compare Engine::score against direct raw Qwen3_5Model FP64 log_softmax oracle.
    let score_tokens = vec![1, 5, 12, 9, 4, 7, 15];
    let eng_score = eng1
        .score(score_tokens.clone(), 1, ScoreOptions::default())
        .unwrap();
    assert_eq!(eng_score.scored_tokens, score_tokens.len() - 1);
    assert!((eng_score.perplexity - eng_score.mean_nll.exp()).abs() < 1e-12);
    {
        let ctx = CudaContext::new(0).unwrap();
        let stream = CudaStream::new(&ctx).unwrap();
        let raw_m = Qwen3_5Model::load(&ctx, &q35_path, &LoadOptions::default()).unwrap();
        let mut raw_st = raw_m.new_state(&ctx, 128).unwrap();
        let raw_logits = raw_m
            .forward(
                &ctx,
                &stream,
                &mut raw_st,
                &score_tokens[..score_tokens.len() - 1],
                None,
                false,
            )
            .unwrap();
        let v = raw_m.config.text.vocab_size as usize;
        for (i, &tgt) in score_tokens.iter().enumerate().skip(1) {
            let lsm = log_softmax_row(&raw_logits[(i - 1) * v..i * v]);
            assert!((lsm[tgt as usize] - eng_score.token_logprobs[i - 1]).abs() < 1e-5);
        }
    }
    eng1.shutdown();

    // Multi-lane concurrent engine (`concurrency = 4`, `decision_lanes = 1`, chunked prefill = 2).
    let eng4 = Engine::start(EngineOptions {
        artifact_path: q35_path.clone(),
        concurrency: 4,
        decision_lanes: 1,
        prefill_chunk_size: 2,
        kv_capacity: KvCapacityPolicy::explicit_capacity(256),
        ..EngineOptions::default()
    })
    .unwrap();
    let streamed = Arc::new(Mutex::new(Vec::new()));
    let streamed_cb = Arc::clone(&streamed);
    let h_a = eng4
        .submit(
            GenerationRequest::greedy(vec![1, 5, 12, 9, 4], 6),
            Some(Box::new(move |ev| {
                streamed_cb.lock().unwrap().push(ev.token_id)
            })),
        )
        .unwrap();
    let h_b = eng4
        .submit(GenerationRequest::greedy(vec![3, 7, 14, 19], 5), None)
        .unwrap();
    let mut dec_req = GenerationRequest::greedy(vec![8, 2, 11], 4);
    dec_req.decision = true;
    let h_dec = eng4.submit(dec_req, None).unwrap();
    let h_cancel = eng4
        .submit(GenerationRequest::greedy(vec![4, 6, 8, 10, 12], 40), None)
        .unwrap();
    h_cancel.cancel();

    let res_a4 = h_a.wait().unwrap();
    let res_b4 = h_b.wait().unwrap();
    let res_dec4 = h_dec.wait().unwrap();
    let res_cancel = h_cancel.wait().unwrap();

    assert_eq!(res_a4.tokens, r_a1.tokens);
    assert_eq!(*streamed.lock().unwrap(), r_a1.tokens);
    assert_eq!(res_b4.tokens, r_b1.tokens);
    assert_eq!(res_dec4.tokens, r_dec1.tokens);
    assert_eq!(res_cancel.finish_reason, FinishReason::Cancelled);

    // 3. Real GPU Prefix Cache Snapshot Reuse across BOTH GDN+KV (Qwen3.5) and Looped KV (Inkling2).
    // Turn 1 had 5 prompt + 6 completion tokens (5 fed through KV/GDN -> Endpoint frontier = 10).
    let ext_prompt: Vec<i32> = [1, 5, 12, 9, 4]
        .into_iter()
        .chain(r_a1.tokens.iter().take(5).copied())
        .chain(std::iter::once(17))
        .collect();
    let reused = eng4
        .generate(GenerationRequest::greedy(ext_prompt.clone(), 4))
        .unwrap();
    assert!(reused.cached_prefix_tokens > 0);
    assert!(eng4.stats().prefix_cache_hits >= 1);

    let mut cold_req = GenerationRequest::greedy(ext_prompt, 4);
    cold_req.allow_prefix_reuse = false;
    let cold = eng4.generate(cold_req).unwrap();
    assert_eq!(cold.cached_prefix_tokens, 0);
    assert_eq!(reused.tokens, cold.tokens);
    eng4.shutdown();

    // Inkling 2 prefix-cache reuse parity check.
    let ink_eng = Engine::start(EngineOptions {
        artifact_path: ink_path,
        concurrency: 2,
        kv_capacity: KvCapacityPolicy::explicit_capacity(256),
        ..EngineOptions::default()
    })
    .unwrap();
    let ink_turn1 = ink_eng
        .generate(GenerationRequest::greedy(vec![2, 8, 11, 3], 4))
        .unwrap();
    let ink_p2: Vec<i32> = [2, 8, 11, 3]
        .into_iter()
        .chain(ink_turn1.tokens.iter().take(3).copied())
        .chain(std::iter::once(21))
        .collect();
    let ink_reused = ink_eng
        .generate(GenerationRequest::greedy(ink_p2.clone(), 4))
        .unwrap();
    assert!(ink_reused.cached_prefix_tokens > 0);
    let mut ink_cold_req = GenerationRequest::greedy(ink_p2, 4);
    ink_cold_req.allow_prefix_reuse = false;
    let ink_cold = ink_eng.generate(ink_cold_req).unwrap();
    assert_eq!(ink_reused.tokens, ink_cold.tokens);
    ink_eng.shutdown();

    // 4. Real GPU N-gram speculative decode + GDN/KV rollback correctness.
    let spec_eng = Engine::start(EngineOptions {
        artifact_path: q35_path,
        concurrency: 1,
        kv_capacity: KvCapacityPolicy::explicit_capacity(256),
        speculative: SpeculativeOptions {
            ngram_draft_tokens: 4,
            ngram_min_match: 3,
            ..SpeculativeOptions::default()
        },
        ..EngineOptions::default()
    })
    .unwrap();
    // Turn 1 populates the session N-gram archive; Turn 2 shares `[5, 12, 9, 4]` with a shifted opener
    // so N-gram drafts trigger mid-decode and exercise GPU GDN/KV verification & rollback on rejection.
    let _prime = spec_eng
        .generate(GenerationRequest::greedy(vec![1, 5, 12, 9, 4], 8))
        .unwrap();
    let probe_prompt = vec![2, 5, 12, 9, 4];
    let spec_res = spec_eng
        .generate(GenerationRequest::greedy(probe_prompt.clone(), 8))
        .unwrap();
    assert!(
        spec_res.spec_proposed_tokens > 0,
        "expected N-gram drafter to propose tokens from session archive"
    );

    let plain_eng = Engine::start(EngineOptions {
        artifact_path: dir.join("q35.infernix"),
        concurrency: 1,
        kv_capacity: KvCapacityPolicy::explicit_capacity(256),
        ..EngineOptions::default()
    })
    .unwrap();
    let plain_res = plain_eng
        .generate(GenerationRequest::greedy(probe_prompt, 8))
        .unwrap();
    assert_eq!(
        spec_res.tokens, plain_res.tokens,
        "speculative decode+rollback diverged from plain greedy decode"
    );
    spec_eng.shutdown();
    plain_eng.shutdown();

    let _ = fs::remove_dir_all(&dir);
}
