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
async fn http_api_generation_and_scoring_end_to_end() {
    if !has_cuda_gpu() {
        eprintln!("skipping http_api_generation_and_scoring_end_to_end: no CUDA GPU available");
        return;
    }

    let tmp = unique_tmp("e2e");
    let model_path = tmp.join("q35.infernix");
    write_q35_artifact(&model_path);

    let gen_opts = ServeOptions {
        artifact_path: model_path.clone(),
        host: "127.0.0.1".into(),
        port: 0,
        api_key: "test-key".into(),
        model_id_override: Some("q35-test".into()),
        kv_capacity: KvCapacityPolicy::explicit_capacity(256),
        max_context: 256,
        logits_dtype: LogitsDtype::Fp32,
        ..ServeOptions::default()
    };
    let gen_engine = Arc::new(Engine::start(gen_opts.to_engine_options()).unwrap());
    let gen_ctx = Arc::new(ServingContext::new(Arc::clone(&gen_engine), gen_opts));
    let gen_srv = BoundHttpServer::bind(gen_ctx).await.unwrap();
    let gen_addr = gen_srv.local_addr();
    let (gen_tx, gen_rx) = oneshot::channel::<()>();
    let gen_task = tokio::spawn(async move {
        gen_srv
            .serve_until(async {
                let _ = gen_rx.await;
            })
            .await
            .unwrap();
    });

    // Public health + metrics without API key
    let r = http_request(gen_addr, "GET", "/health", &[], None).await;
    assert_eq!(r.status, 200);
    assert_eq!(r.json()["status"], "ok");

    let r = http_request(gen_addr, "GET", "/metrics", &[], None).await;
    assert_eq!(r.status, 200);
    assert!(r.body.contains("infernix_requests_completed_total"));

    let r = http_request(gen_addr, "GET", "/metrics?format=json", &[], None).await;
    assert_eq!(r.status, 200);
    assert_eq!(r.json()["model"], "q35-test");

    // CORS preflight and 401 enforcement
    let r = http_request(gen_addr, "OPTIONS", "/v1/models", &[], None).await;
    assert_eq!(r.status, 204);
    assert_eq!(
        r.headers
            .get("access-control-allow-origin")
            .map(String::as_str),
        Some("*")
    );

    let r = http_request(gen_addr, "GET", "/v1/models", &[], None).await;
    assert_eq!(r.status, 401);

    let auth = [("Authorization", "Bearer test-key")];
    let xkey = [("x-api-key", "test-key")];

    // /v1/models, /v1/v1/models alias, /v1/models/{id}, /monitor, /slots
    let r = http_request(gen_addr, "GET", "/v1/models", &auth, None).await;
    assert_eq!(r.status, 200);
    assert_eq!(r.json()["data"][0]["id"], "q35-test");

    let r = http_request(gen_addr, "GET", "/v1/v1/models", &auth, None).await;
    assert_eq!(r.status, 200);
    assert_eq!(r.json()["data"][0]["id"], "q35-test");

    let r = http_request(gen_addr, "GET", "/v1/models/q35-test", &auth, None).await;
    assert_eq!(r.status, 200);

    let r = http_request(gen_addr, "GET", "/monitor", &auth, None).await;
    assert_eq!(r.status, 200);
    assert_eq!(r.json()["slots"].as_array().unwrap().len(), 1);

    let r = http_request(gen_addr, "GET", "/slots", &auth, None).await;
    assert_eq!(r.status, 200);
    assert_eq!(r.json().as_array().unwrap().len(), 1);

    // OpenAI Chat Completions sync + alias + SSE stream
    let chat_req = json!({
        "model": "q35-test",
        "messages": [{"role": "user", "content": "Hello"}],
        "max_completion_tokens": 4,
        "temperature": 0.0
    })
    .to_string();
    let r = http_request(
        gen_addr,
        "POST",
        "/v1/chat/completions",
        &auth,
        Some(&chat_req),
    )
    .await;
    assert_eq!(r.status, 200);
    let cj = r.json();
    assert_eq!(cj["object"], "chat.completion");
    assert_eq!(cj["usage"]["completion_tokens"], 4);

    let r = http_request(
        gen_addr,
        "POST",
        "/v1/v1/chat/completions",
        &auth,
        Some(&chat_req),
    )
    .await;
    assert_eq!(r.status, 200);

    let chat_stream = json!({
        "model": "q35-test",
        "messages": [{"role": "user", "content": "Hi"}],
        "max_tokens": 3,
        "temperature": 0.0,
        "stream": true
    })
    .to_string();
    let r = http_request(
        gen_addr,
        "POST",
        "/v1/chat/completions",
        &auth,
        Some(&chat_stream),
    )
    .await;
    assert_eq!(r.status, 200);
    assert!(r.body.contains("chat.completion.chunk"));
    assert!(r.body.contains("data: [DONE]"));

    // OpenAI Responses sync + CRUD + stream + 426 WS
    let resp_req = json!({
        "model": "q35-test",
        "input": "hello",
        "max_output_tokens": 3,
        "temperature": 0.0,
        "store": true
    })
    .to_string();
    let r = http_request(gen_addr, "POST", "/v1/responses", &auth, Some(&resp_req)).await;
    assert_eq!(r.status, 200);
    let rj = r.json();
    let resp_id = rj["id"].as_str().unwrap().to_owned();
    assert_eq!(rj["status"], "incomplete");

    let r = http_request(
        gen_addr,
        "GET",
        &format!("/v1/responses/{resp_id}"),
        &auth,
        None,
    )
    .await;
    assert_eq!(r.status, 200);
    let r = http_request(
        gen_addr,
        "GET",
        &format!("/v1/responses/{resp_id}/input_items"),
        &auth,
        None,
    )
    .await;
    assert_eq!(r.status, 200);
    let r = http_request(
        gen_addr,
        "POST",
        "/v1/responses/input_tokens",
        &auth,
        Some(&resp_req),
    )
    .await;
    assert_eq!(r.status, 200);
    assert!(r.json()["input_tokens"].as_u64().unwrap() > 0);
    let r = http_request(
        gen_addr,
        "DELETE",
        &format!("/v1/responses/{resp_id}"),
        &auth,
        None,
    )
    .await;
    assert_eq!(r.status, 200);
    assert_eq!(r.json()["deleted"], true);

    let resp_stream = json!({
        "model": "q35-test",
        "input": "hello",
        "max_output_tokens": 3,
        "stream": true
    })
    .to_string();
    let r = http_request(gen_addr, "POST", "/v1/responses", &auth, Some(&resp_stream)).await;
    assert_eq!(r.status, 200);
    assert!(r.body.contains("response.created"));
    assert!(r.body.contains("response.output_text.delta"));
    assert!(r.body.contains("response.incomplete"));

    let r = http_request(
        gen_addr,
        "GET",
        "/v1/responses",
        &[
            ("Authorization", "Bearer test-key"),
            ("Upgrade", "websocket"),
        ],
        None,
    )
    .await;
    assert_eq!(r.status, 426);

    // Anthropic Messages sync + count_tokens + stream
    let msg_req = json!({
        "model": "q35-test",
        "messages": [{"role": "user", "content": "Hello"}],
        "max_tokens": 4,
        "temperature": 0.0
    })
    .to_string();
    let r = http_request(gen_addr, "POST", "/v1/messages", &xkey, Some(&msg_req)).await;
    assert_eq!(r.status, 200);
    assert!(r.headers.contains_key("request-id"));
    assert_eq!(r.json()["type"], "message");

    let r = http_request(
        gen_addr,
        "POST",
        "/v1/messages/count_tokens",
        &xkey,
        Some(&msg_req),
    )
    .await;
    assert_eq!(r.status, 200);
    assert!(r.json()["input_tokens"].as_u64().unwrap() > 0);

    let msg_stream = json!({
        "model": "q35-test",
        "messages": [{"role": "user", "content": "Hi"}],
        "max_tokens": 3,
        "stream": true
    })
    .to_string();
    let r = http_request(gen_addr, "POST", "/v1/messages", &xkey, Some(&msg_stream)).await;
    assert_eq!(r.status, 200);
    assert!(r.body.contains("event: message_start"));
    assert!(r.body.contains("event: content_block_delta"));
    assert!(r.body.contains("event: message_stop"));

    // /v1/decide & /v1/systemone
    let dec_req = json!({
        "state": { "text": "Pick A, B, or C" },
        "questions": [{
            "id": "q1",
            "kind": "choice",
            "instructions": "Pick one",
            "options": [{"name": "A"}, {"name": "B"}, {"name": "C"}]
        }]
    })
    .to_string();
    let r = http_request(gen_addr, "POST", "/v1/decide", &auth, Some(&dec_req)).await;
    assert_eq!(r.status, 200);
    let dj: Value = r.json();
    let ans = &dj["answers"][0];
    let probs = ans["probabilities"].as_object().unwrap();
    let sum: f64 = probs.values().map(|v| v.as_f64().unwrap()).sum();
    assert!((sum - 1.0).abs() < 1e-4, "sum={sum}");
    let mass = ans["answer_mass"].as_f64().unwrap();
    assert!(
        mass.is_finite() && mass > 0.0 && mass <= 1.0001,
        "mass={mass}"
    );

    let r = http_request(gen_addr, "POST", "/v1/systemone", &auth, Some(&dec_req)).await;
    assert_eq!(r.status, 200);

    let _ = gen_tx.send(());
    gen_task.await.unwrap();
    gen_engine.shutdown();

    // Separate --causal-scoring server: /v1/score succeeds, /v1/chat/completions returns 501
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

    let score_body = json!({ "tokens": [1, 2, 3, 4, 5], "first_target": 1 }).to_string();
    let r = http_request(score_addr, "POST", "/v1/score", &[], Some(&score_body)).await;
    assert_eq!(r.status, 200);
    let sj = r.json();
    let nll = sj["mean_nll"].as_f64().unwrap();
    let ppl = sj["perplexity"].as_f64().unwrap();
    assert!(nll.is_finite() && ppl.is_finite());
    assert!((ppl - nll.exp()).abs() < 1e-6);

    let r = http_request(
        score_addr,
        "POST",
        "/v1/chat/completions",
        &[],
        Some(&chat_req),
    )
    .await;
    assert_eq!(r.status, 501);

    let _ = sc_tx.send(());
    sc_task.await.unwrap();
    score_engine.shutdown();
    let _ = fs::remove_dir_all(&tmp);
}
