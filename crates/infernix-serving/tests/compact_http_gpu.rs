#[allow(dead_code)]
#[path = "http_api_gpu/fixtures.rs"]
mod fixtures;

use std::fs;
use std::sync::Arc;

use fixtures::{http_request, unique_tmp, write_q35_artifact};
use infernix_product::serve_options::ServeOptions;
use infernix_runtime::engine::Engine;
use infernix_runtime::types::{KvCapacityPolicy, LogitsDtype};
use infernix_serving::prompt_bridge::ServingContext;
use infernix_serving::server::BoundHttpServer;
use serde_json::{Value, json};
use tokio::sync::oneshot;

fn has_cuda_gpu() -> bool {
    infernix_core::cuda::device_count().is_ok_and(|n| n > 0)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn responses_compact_gpu_multi_turn_budget_and_causal_scoring_501() {
    if !has_cuda_gpu() {
        eprintln!(
            "skipping responses_compact_gpu_multi_turn_budget_and_causal_scoring_501: no CUDA GPU"
        );
        return;
    }

    let tmp = unique_tmp("compact_http");
    let model_path = tmp.join("q35.infernix");
    write_q35_artifact(&model_path);

    let gen_opts = ServeOptions {
        artifact_path: model_path.clone(),
        host: "127.0.0.1".into(),
        port: 0,
        api_key: "test-key".into(),
        model_id_override: Some("q35-compact".into()),
        kv_capacity: KvCapacityPolicy::explicit_capacity(1024),
        max_context: 1024,
        logits_dtype: LogitsDtype::Fp32,
        ..ServeOptions::default()
    };
    let engine = Arc::new(Engine::start(gen_opts.to_engine_options()).unwrap());
    let ctx = Arc::new(ServingContext::new(Arc::clone(&engine), gen_opts));
    let srv = BoundHttpServer::bind(ctx).await.unwrap();
    let addr = srv.local_addr();
    let (tx, rx) = oneshot::channel::<()>();
    let task = tokio::spawn(async move {
        srv.serve_until(async {
            let _ = rx.await;
        })
        .await
        .unwrap();
    });

    let auth = [("Authorization", "Bearer test-key")];

    // 1. Multi-turn conversation (1 system + 5 conversational items -> 6 items)
    let multi_turn = json!({
        "model": "q35-compact",
        "keep_recent": 2,
        "max_output_tokens": 16,
        "temperature": 0.0,
        "input": [
            { "role": "system", "content": "You are a concise systems assistant." },
            { "role": "user", "content": "We picked Rust 2024 and CUDA 12." },
            { "role": "assistant", "content": "Understood: Rust 2024 and CUDA 12." },
            { "role": "user", "content": "Keep file sizes under 500 lines." },
            { "role": "user", "content": "Now summarize current status." },
            { "role": "assistant", "content": "Ready to check current status." }
        ]
    });
    let r = http_request(
        addr,
        "POST",
        "/v1/responses/compact",
        &auth,
        Some(&multi_turn.to_string()),
    )
    .await;
    assert_eq!(r.status, 200, "body: {}", r.body);
    let body: Value = r.json();
    assert!(body["id"].as_str().unwrap().starts_with("cmp_"));
    assert_eq!(body["object"], "response.compaction");
    assert_eq!(body["model"], "q35-compact");
    assert!(body["created_at"].as_u64().unwrap() > 0);

    let out = body["output"].as_array().unwrap();
    // 1 system + 1 compacted summary + 2 recent = 4 items (< 6 input items)
    assert_eq!(out.len(), 4, "expected 4 compacted items, got: {out:?}");
    assert_eq!(out[0]["role"], "system");
    assert_eq!(out[0]["content"], "You are a concise systems assistant.");

    assert_eq!(out[1]["type"], "message");
    assert_eq!(out[1]["role"], "assistant");
    assert_eq!(out[1]["compacted"], true);
    assert_eq!(out[1]["compacted_items"], 3);
    assert_eq!(out[1]["content"][0]["type"], "output_text");
    let summary_text = out[1]["content"][0]["text"].as_str().unwrap();
    assert!(!summary_text.is_empty(), "summary text must be non-empty");

    assert_eq!(out[2]["content"], "Now summarize current status.");
    assert_eq!(out[3]["content"], "Ready to check current status.");

    let in_toks = body["usage"]["input_tokens"].as_u64().unwrap();
    let out_toks = body["usage"]["output_tokens"].as_u64().unwrap();
    let tot_toks = body["usage"]["total_tokens"].as_u64().unwrap();
    assert!(in_toks > 0);
    assert!(out_toks > 0 && out_toks <= 16);
    assert_eq!(tot_toks, in_toks + out_toks);

    // 2. Single-turn input handled cleanly without panicking
    let single = json!({
        "model": "q35-compact",
        "input": "hello"
    });
    let r = http_request(
        addr,
        "POST",
        "/v1/responses/compact",
        &auth,
        Some(&single.to_string()),
    )
    .await;
    assert_eq!(r.status, 200);
    let sb = r.json();
    assert_eq!(sb["output"].as_array().unwrap().len(), 1);
    assert!(sb["usage"]["input_tokens"].as_u64().unwrap() > 0);
    assert_eq!(sb["usage"]["output_tokens"], 0);
    assert_eq!(sb["usage"]["total_tokens"], sb["usage"]["input_tokens"]);

    // 3. Within target_tokens budget returns intact items with accurate input_tokens
    let within_budget = json!({
        "model": "q35-compact",
        "target_tokens": 100_000,
        "input": [
            { "role": "user", "content": "turn 1" },
            { "role": "assistant", "content": "turn 2" },
            { "role": "user", "content": "turn 3" }
        ]
    });
    let r = http_request(
        addr,
        "POST",
        "/v1/responses/compact",
        &auth,
        Some(&within_budget.to_string()),
    )
    .await;
    assert_eq!(r.status, 200);
    let wb = r.json();
    assert_eq!(wb["output"].as_array().unwrap().len(), 3);
    assert!(wb["usage"]["input_tokens"].as_u64().unwrap() > 0);
    assert_eq!(wb["usage"]["output_tokens"], 0);

    let _ = tx.send(());
    task.await.unwrap();
    engine.shutdown();

    // 4. Under --causal-scoring, /v1/responses/compact MUST return HTTP 501 generation_not_enabled
    let score_opts = ServeOptions {
        artifact_path: model_path,
        host: "127.0.0.1".into(),
        port: 0,
        causal_scoring: true,
        kv_capacity: KvCapacityPolicy::explicit_capacity(256),
        max_context: 256,
        ..ServeOptions::default()
    };
    let score_engine = Arc::new(Engine::start(score_opts.to_engine_options()).unwrap());
    let score_ctx = Arc::new(ServingContext::new(Arc::clone(&score_engine), score_opts));
    let score_srv = BoundHttpServer::bind(score_ctx).await.unwrap();
    let score_addr = score_srv.local_addr();
    let (sc_tx, sc_rx) = oneshot::channel::<()>();
    let sc_task = tokio::spawn(async move {
        score_srv
            .serve_until(async {
                let _ = sc_rx.await;
            })
            .await
            .unwrap();
    });

    let r = http_request(
        score_addr,
        "POST",
        "/v1/responses/compact",
        &[],
        Some(&multi_turn.to_string()),
    )
    .await;
    assert_eq!(r.status, 501, "body: {}", r.body);
    assert_eq!(r.json()["error"]["code"], "generation_not_enabled");

    let _ = sc_tx.send(());
    sc_task.await.unwrap();
    score_engine.shutdown();
    let _ = fs::remove_dir_all(&tmp);
}
