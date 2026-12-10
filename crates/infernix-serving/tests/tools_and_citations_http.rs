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
use serde_json::json;
use tokio::sync::oneshot;

fn has_cuda_gpu() -> bool {
    infernix_core::cuda::device_count().is_ok_and(|n| n > 0)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn http_tools_citations_loop_guard_and_validation_gpu() {
    if !has_cuda_gpu() {
        eprintln!("skipping http_tools_citations_loop_guard_and_validation_gpu: no CUDA GPU");
        return;
    }
    let tmp = unique_tmp("tools_cit_http");
    let model_path = tmp.join("q35.infernix");
    write_q35_artifact(&model_path);

    let opts = ServeOptions {
        artifact_path: model_path,
        host: "127.0.0.1".into(),
        port: 0,
        api_key: "test-key".into(),
        model_id_override: Some("q35-tools".into()),
        kv_capacity: KvCapacityPolicy::explicit_capacity(1024),
        max_context: 1024,
        logits_dtype: LogitsDtype::Fp32,
        ..ServeOptions::default()
    };
    let engine = Arc::new(Engine::start(opts.to_engine_options()).unwrap());
    let ctx = Arc::new(ServingContext::new(Arc::clone(&engine), opts));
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
    let xkey = [("x-api-key", "test-key")];

    // M3: overflow validation on max_tokens / top_k / max_output_tokens
    let ov_chat = json!({"model": "q35-tools", "max_tokens": 5_000_000_000u64, "messages": [{"role": "user", "content": "hi"}]});
    assert_eq!(
        http_request(
            addr,
            "POST",
            "/v1/chat/completions",
            &auth,
            Some(&ov_chat.to_string())
        )
        .await
        .status,
        400
    );
    let ov_topk = json!({"model": "q35-tools", "top_k": 5_000_000_000u64, "messages": [{"role": "user", "content": "hi"}]});
    assert_eq!(
        http_request(
            addr,
            "POST",
            "/v1/chat/completions",
            &auth,
            Some(&ov_topk.to_string())
        )
        .await
        .status,
        400
    );
    let ov_resp =
        json!({"model": "q35-tools", "max_output_tokens": 5_000_000_000u64, "input": "hi"});
    assert_eq!(
        http_request(
            addr,
            "POST",
            "/v1/responses",
            &auth,
            Some(&ov_resp.to_string())
        )
        .await
        .status,
        400
    );
    let ov_ant = json!({"model": "q35-tools", "max_tokens": 5_000_000_000u64, "messages": [{"role": "user", "content": "hi"}]});
    assert_eq!(
        http_request(
            addr,
            "POST",
            "/v1/messages",
            &xkey,
            Some(&ov_ant.to_string())
        )
        .await
        .status,
        400
    );

    // Chat LoopGuard (identical call + identical result) sync & SSE
    let chat_loop = json!({
        "model": "q35-tools",
        "messages": [
            {"role": "assistant", "tool_calls": [{"id": "c1", "function": {"name": "ping", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "ok"},
            {"role": "assistant", "tool_calls": [{"id": "c2", "function": {"name": "ping", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c2", "content": "ok"},
            {"role": "assistant", "tool_calls": [{"id": "c3", "function": {"name": "ping", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c3", "content": "ok"}
        ],
        "tools": [{"type": "function", "function": {"name": "ping", "parameters": {"type": "object"}}}]
    });
    let r = http_request(
        addr,
        "POST",
        "/v1/chat/completions",
        &auth,
        Some(&chat_loop.to_string()),
    )
    .await;
    assert_eq!(r.status, 200);
    assert!(
        r.json()["choices"][0]["message"]["content"]
            .as_str()
            .unwrap()
            .contains("[ToolLoopGuard:")
    );

    let mut chat_sse = chat_loop;
    chat_sse["stream"] = json!(true);
    let r = http_request(
        addr,
        "POST",
        "/v1/chat/completions",
        &auth,
        Some(&chat_sse.to_string()),
    )
    .await;
    assert_eq!(r.status, 200);
    assert!(r.body.contains("[ToolLoopGuard:") && r.body.contains("data: [DONE]"));

    // Responses LoopGuard & M4 SSE sequence_number + H4 quoted input handling
    let resp_loop = json!({
        "model": "q35-tools",
        "input": [
            {"type": "function_call", "call_id": "c1", "name": "ping", "arguments": "{\"x\":1}"},
            {"type": "function_call_output", "call_id": "c1", "output": "ok"},
            {"type": "function_call", "call_id": "c2", "name": "ping", "arguments": "{\"x\":1}"},
            {"type": "function_call_output", "call_id": "c2", "output": "ok"},
            {"type": "function_call", "call_id": "c3", "name": "ping", "arguments": "{\"x\":1}"},
            {"type": "function_call_output", "call_id": "c3", "output": "ok"}
        ]
    });
    let r = http_request(
        addr,
        "POST",
        "/v1/responses",
        &auth,
        Some(&resp_loop.to_string()),
    )
    .await;
    assert_eq!(r.status, 200);
    assert!(
        r.json()["output"][0]["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("[ToolLoopGuard:")
    );

    let resp_gen = json!({
        "model": "q35-tools",
        "instructions": "Be terse",
        "max_output_tokens": 4,
        "stream": true,
        "input": [{"role": "user", "content": "Hello \"world\"\nline2"}]
    });
    let r = http_request(
        addr,
        "POST",
        "/v1/responses",
        &auth,
        Some(&resp_gen.to_string()),
    )
    .await;
    assert_eq!(r.status, 200);
    assert!(r.body.contains("\"sequence_number\":0"));
    assert!(r.body.contains("response.output_text.done"));

    // Anthropic LoopGuard + document citations + count_tokens
    let ant_loop = json!({
        "model": "q35-tools",
        "max_tokens": 16,
        "messages": [
            {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "ping", "input": {}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "ok"}]},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "t2", "name": "ping", "input": {}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t2", "content": "ok"}]},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "t3", "name": "ping", "input": {}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t3", "content": "ok"}]}
        ]
    });
    let r = http_request(
        addr,
        "POST",
        "/v1/messages",
        &xkey,
        Some(&ant_loop.to_string()),
    )
    .await;
    assert_eq!(r.status, 200);
    assert!(
        r.json()["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("[ToolLoopGuard:")
    );

    let doc_req = json!({
        "model": "q35-tools",
        "system": "Answer using sources.",
        "max_tokens": 8,
        "tools": [
            {"type": "tool_search_tool_regex_20251119", "name": "tool_search"},
            {"name": "lookup", "description": "Lookup", "defer_loading": true, "input_schema": {"type": "object"}}
        ],
        "messages": [{"role": "user", "content": [
            {"type": "document", "title": "Memo", "citations": {"enabled": true}, "source": {"type": "text", "data": "Revenue rose 15%."}},
            {"type": "text", "text": "What changed?"}
        ]}]
    });
    let r = http_request(
        addr,
        "POST",
        "/v1/messages/count_tokens",
        &xkey,
        Some(&doc_req.to_string()),
    )
    .await;
    assert_eq!(r.status, 200);
    assert!(r.json()["input_tokens"].as_u64().unwrap() > 0);
    let r = http_request(
        addr,
        "POST",
        "/v1/messages",
        &xkey,
        Some(&doc_req.to_string()),
    )
    .await;
    assert_eq!(r.status, 200);
    assert_eq!(r.json()["type"], "message");

    let _ = tx.send(());
    task.await.unwrap();
    let _ = fs::remove_dir_all(&tmp);
}
