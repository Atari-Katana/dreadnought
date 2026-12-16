//! Anthropic Messages API (`POST /v1/messages` + SSE events + `POST /v1/messages/count_tokens`,
//! `src/serve/anthropic_messages_*`).

use std::convert::Infallible;
use std::sync::Arc;

use axum::Json;
use axum::extract::State;
use axum::http::HeaderValue;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use infernix_runtime::types::{FinishReason, GenerationRequest};
use serde_json::{Value, json};
use tokio_stream::wrappers::UnboundedReceiverStream;

use crate::citations::{
    CitationRegistry, CitedTextBlock, apply_citations, extract_and_lower_documents,
    to_anthropic_content_blocks,
};
use crate::error::{ApiError, next_id};
use crate::openai_chat::{build_sampling_from_body, build_stop_policy};
use crate::prompt_bridge::{ServingContext, extract_text};
use crate::tool_calls::{
    DeferredToolPartition, ParsedToolCall, SearchToolSpec, ToolLoopGuard,
    build_tool_search_result_block, extract_tool_names, parse_tool_calls, partition_deferred_tools,
    search_deferred_tools,
};

fn stop_reason_anthropic(r: FinishReason) -> &'static str {
    match r {
        FinishReason::Length => "max_tokens",
        FinishReason::ToolCalls => "tool_use",
        FinishReason::Stop | FinishReason::Cancelled | FinishReason::None | FinishReason::Error => {
            "end_turn"
        }
    }
}

fn extract_system_text(body: &Value) -> String {
    body.get("system").map(extract_text).unwrap_or_default()
}

struct AnthropicPrep {
    prompt_tokens: Vec<i32>,
    registry: CitationRegistry,
    partition: DeferredToolPartition,
    tool_names: Vec<String>,
}

fn with_req_id(mut resp: Response, req_id: &str) -> Response {
    if let Ok(hv) = HeaderValue::from_str(req_id) {
        resp.headers_mut().insert("request-id", hv);
    }
    resp
}

pub fn build_anthropic_search_tool_schema(spec: &SearchToolSpec) -> Value {
    let arg = if spec.is_regex { "pattern" } else { "query" };
    json!({"name": spec.name, "description": "Search deferred tools", "input_schema": {"type": "object", "properties": {arg: {"type": "string"}}, "required": [arg]}})
}

fn prepare_anthropic_prompt(
    ctx: &ServingContext,
    body: &Value,
    msgs_val: &Value,
    add_gen: bool,
) -> Result<AnthropicPrep, ApiError> {
    let arr = msgs_val
        .as_array()
        .ok_or_else(|| ApiError::invalid_request("'messages' must be an array"))?;
    let (mut lowered_msgs, registry) = extract_and_lower_documents(arr);
    let sys = extract_system_text(body);
    if !sys.is_empty() {
        lowered_msgs.insert(0, json!({"role": "system", "content": sys}));
    }
    let partition = partition_deferred_tools(body.get("tools"), Some(msgs_val));
    let mut active_plus_search = partition.active_tools.clone();
    active_plus_search.extend(
        partition
            .search_tools
            .iter()
            .map(build_anthropic_search_tool_schema),
    );
    let tools_opt = (!active_plus_search.is_empty()).then_some(Value::Array(active_plus_search));
    let tool_names = extract_tool_names(tools_opt.as_ref());
    let (prompt_tokens, _) =
        ctx.encode_messages_with_tools(&Value::Array(lowered_msgs), tools_opt.as_ref(), add_gen)?;
    Ok(AnthropicPrep {
        prompt_tokens,
        registry,
        partition,
        tool_names,
    })
}

fn build_anthropic_content_and_stop(
    raw_text: &str,
    finish_reason: FinishReason,
    prep: &AnthropicPrep,
    body: &Value,
    guard: &ToolLoopGuard,
) -> (Vec<Value>, Vec<ParsedToolCall>, Vec<Value>, &'static str) {
    let parsed = parse_tool_calls(
        raw_text,
        !prep.tool_names.is_empty(),
        &prep.tool_names,
        "toolu",
    );
    let (mut client_calls, mut search_blocks) = (Vec::new(), Vec::new());
    for call in parsed.tool_calls {
        if let Some(spec) = prep
            .partition
            .search_tools
            .iter()
            .find(|s| s.name == call.name)
        {
            let args: Value =
                serde_json::from_str(&call.arguments_json).unwrap_or_else(|_| json!({}));
            let query = args
                .get(if spec.is_regex { "pattern" } else { "query" })
                .and_then(Value::as_str)
                .unwrap_or("");
            let limit = args
                .get("limit")
                .and_then(Value::as_u64)
                .and_then(|n| usize::try_from(n).ok())
                .unwrap_or(
                    infernix_core::tuning::active_tuning()
                        .serving
                        .default_tool_search_limit,
                )
                .clamp(1, 100);
            let matches =
                search_deferred_tools(&prep.partition.deferred_tools, query, spec.is_regex, limit);
            let srv_id = next_id("srvtoolu");
            search_blocks.push(
                json!({"type": "server_tool_use", "id": srv_id, "name": call.name, "input": args}),
            );
            search_blocks.push(build_tool_search_result_block(&srv_id, &matches));
        } else {
            client_calls.push(call);
        }
    }
    if let Some(det) = guard.check_with_generated(body, "messages", &client_calls) {
        return (
            vec![json!({"type": "text", "text": det.message})],
            Vec::new(),
            Vec::new(),
            "end_turn",
        );
    }
    let mut content = to_anthropic_content_blocks(&apply_citations(&parsed.text, &prep.registry));
    content.extend(search_blocks.iter().cloned());
    let emit_client_calls = !client_calls.is_empty() && finish_reason != FinishReason::Cancelled;
    if emit_client_calls {
        content.extend(format_anthropic_tool_use_blocks(&client_calls));
    } else {
        client_calls.clear();
    }
    if content.is_empty() {
        content.push(json!({"type": "text", "text": ""}));
    }
    let eff = if emit_client_calls && finish_reason != FinishReason::Length {
        FinishReason::ToolCalls
    } else {
        finish_reason
    };
    (
        content,
        client_calls,
        search_blocks,
        stop_reason_anthropic(eff),
    )
}

pub async fn handle_anthropic_messages(
    State(ctx): State<Arc<ServingContext>>,
    Json(body): Json<Value>,
) -> Result<Response, ApiError> {
    let req_id = next_id("req");
    if let Err(e) = ctx.require_generation() {
        return Err(e.into_anthropic(req_id));
    }
    let msgs = body.get("messages").ok_or_else(|| {
        ApiError::invalid_request("missing 'messages'").into_anthropic(req_id.clone())
    })?;
    let max_tokens = body
        .get("max_tokens")
        .and_then(Value::as_u64)
        .and_then(|n| u32::try_from(n).ok())
        .ok_or_else(|| {
            ApiError::invalid_request("Anthropic API requires valid u32 'max_tokens'")
                .into_anthropic(req_id.clone())
        })?;
    let stream_flag = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let msg_id = next_id("msg");

    let guard = ToolLoopGuard::default();
    if let Some(det) = guard.check_body(&body, "messages") {
        return Ok(anthropic_loop_break_response(
            &req_id,
            &msg_id,
            &ctx.model_id,
            &det.message,
            stream_flag,
        ));
    }

    let prep = prepare_anthropic_prompt(&ctx, &body, msgs, true)
        .map_err(|e| e.into_anthropic(req_id.clone()))?;
    let buffer_output = !prep.tool_names.is_empty() || !prep.registry.is_empty();
    let sampling = build_sampling_from_body(&body, &ctx.options, false)
        .map_err(|e| e.into_anthropic(req_id.clone()))?;
    let req = GenerationRequest {
        prompt_tokens: prep.prompt_tokens.clone(),
        max_tokens,
        sampling,
        stop: build_stop_policy(&ctx, &body),
        decision: false,
        allow_prefix_reuse: ctx.options.allow_prefix_reuse,
        apply_ablate: None,
        tokenizer: ctx.tokenizer.clone(),
        compiled_grammar: None,
        ..GenerationRequest::greedy(Vec::new(), 0)
    };

    if !stream_flag {
        let eng = Arc::clone(&ctx.engine);
        let res = tokio::task::spawn_blocking(move || eng.generate(req))
            .await
            .map_err(|e| {
                ApiError::internal(format!("worker failed: {e}")).into_anthropic(req_id.clone())
            })?
            .map_err(|e| ApiError::invalid_request(e.to_string()).into_anthropic(req_id.clone()))?;
        ctx.metrics
            .record_done(res.prompt_tokens, res.completion_tokens);
        let text = ctx.decode_tokens(&res.tokens);
        let (content, _, _, stop_reason) =
            build_anthropic_content_and_stop(&text, res.finish_reason, &prep, &body, &guard);
        let resp = Json(json!({
            "id": msg_id, "type": "message", "role": "assistant", "model": ctx.model_id,
            "content": content, "stop_reason": stop_reason, "stop_sequence": null,
            "usage": { "input_tokens": res.prompt_tokens, "output_tokens": res.completion_tokens, "cache_read_input_tokens": res.cached_prefix_tokens }
        })).into_response();
        return Ok(with_req_id(resp, &req_id));
    }

    let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<Result<Event, Infallible>>();
    let (ctx_s, mid, in_toks) = (Arc::clone(&ctx), msg_id.clone(), req.prompt_tokens.len());
    tokio::task::spawn_blocking(move || {
        send_ev(
            &tx,
            json!({"type": "message_start", "message": {"id": mid, "type": "message", "role": "assistant", "model": ctx_s.model_id, "content": [], "stop_reason": null, "usage": {"input_tokens": in_toks, "output_tokens": 0}}}),
        );
        let dec = Arc::new(std::sync::Mutex::new(ctx_s.new_stream_decoder()));
        let cb: Option<Box<dyn FnMut(infernix_runtime::types::GenerationTokenEvent) + Send>> =
            if buffer_output {
                None
            } else {
                send_ev(
                    &tx,
                    json!({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
                );
                let (tx_t, dec_t) = (tx.clone(), Arc::clone(&dec));
                Some(Box::new(move |ev| {
                    let text = dec_t
                        .lock()
                        .map_or_else(|_| String::new(), |mut d| d.push_token(ev.token_id));
                    if !text.is_empty() {
                        send_ev(
                            &tx_t,
                            json!({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text}}),
                        );
                    }
                }))
            };
        match ctx_s.engine.submit(req, cb) {
            Ok(h) => match h.wait() {
                Ok(res) => {
                    ctx_s
                        .metrics
                        .record_done(res.prompt_tokens, res.completion_tokens);
                    let stop_reason = if buffer_output {
                        let full = ctx_s.decode_tokens(&res.tokens);
                        let (content, client_calls, search_blocks, sr) =
                            build_anthropic_content_and_stop(
                                &full,
                                res.finish_reason,
                                &prep,
                                &body,
                                &guard,
                            );
                        let text_only: Vec<_> = content
                            .iter()
                            .filter(|b| b["type"].as_str() == Some("text"))
                            .map(|b| CitedTextBlock {
                                text: b["text"].as_str().unwrap_or("").to_owned(),
                                citations: b
                                    .get("citations")
                                    .and_then(Value::as_array)
                                    .cloned()
                                    .unwrap_or_default(),
                            })
                            .collect();
                        let mut idx = emit_cited_sse(&tx, 0, &text_only);
                        for sb in &search_blocks {
                            if sb["type"].as_str() == Some("server_tool_use") {
                                let partial = serde_json::to_string(&sb["input"])
                                    .unwrap_or_else(|_| "{}".into());
                                send_ev(
                                    &tx,
                                    json!({"type": "content_block_start", "index": idx, "content_block": {"type": "server_tool_use", "id": sb["id"], "name": sb["name"], "input": {}}}),
                                );
                                send_ev(
                                    &tx,
                                    json!({"type": "content_block_delta", "index": idx, "delta": {"type": "input_json_delta", "partial_json": partial}}),
                                );
                            } else {
                                send_ev(
                                    &tx,
                                    json!({"type": "content_block_start", "index": idx, "content_block": sb}),
                                );
                            }
                            send_ev(&tx, json!({"type": "content_block_stop", "index": idx}));
                            idx += 1;
                        }
                        emit_anthropic_tool_use_sse(&tx, idx, &client_calls);
                        sr
                    } else {
                        let tail = dec.lock().ok().map(|mut d| d.finish()).unwrap_or_default();
                        if !tail.is_empty() {
                            send_ev(
                                &tx,
                                json!({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": tail}}),
                            );
                        }
                        send_ev(&tx, json!({"type": "content_block_stop", "index": 0}));
                        stop_reason_anthropic(res.finish_reason)
                    };
                    send_ev(
                        &tx,
                        json!({"type": "message_delta", "delta": {"stop_reason": stop_reason, "stop_sequence": null}, "usage": {"output_tokens": res.completion_tokens}}),
                    );
                    send_ev(&tx, json!({"type": "message_stop"}));
                }
                Err(e) => {
                    ctx_s.metrics.record_failed(false);
                    send_ev(
                        &tx,
                        json!({"type": "error", "error": {"type": "api_error", "message": e.to_string()}}),
                    );
                }
            },
            Err(e) => {
                ctx_s.metrics.record_rejected();
                send_ev(
                    &tx,
                    json!({"type": "error", "error": {"type": "invalid_request_error", "message": e.to_string()}}),
                );
            }
        }
    });
    Ok(with_req_id(
        Sse::new(UnboundedReceiverStream::new(rx))
            .keep_alive(KeepAlive::default())
            .into_response(),
        &req_id,
    ))
}

type SseTx = tokio::sync::mpsc::UnboundedSender<Result<Event, Infallible>>;

fn send_ev(tx: &SseTx, v: Value) {
    let ev = v["type"].as_str().unwrap_or("").to_owned();
    let _ = tx.send(Ok(Event::default().event(ev).data(v.to_string())));
}

pub fn format_anthropic_tool_use_blocks(calls: &[ParsedToolCall]) -> Vec<Value> {
    calls
        .iter()
        .map(|c| {
            let input = serde_json::from_str::<Value>(&c.arguments_json)
                .ok()
                .filter(Value::is_object)
                .unwrap_or_else(|| json!({}));
            json!({"type": "tool_use", "id": c.id, "name": c.name, "input": input})
        })
        .collect()
}

pub fn emit_anthropic_tool_use_sse(tx: &SseTx, start_idx: usize, calls: &[ParsedToolCall]) {
    for (off, c) in calls.iter().enumerate() {
        let i = start_idx + off;
        let partial = serde_json::from_str::<Value>(&c.arguments_json)
            .ok()
            .filter(Value::is_object)
            .and_then(|v| serde_json::to_string(&v).ok())
            .unwrap_or_else(|| "{}".into());
        send_ev(
            tx,
            json!({"type": "content_block_start", "index": i, "content_block": {"type": "tool_use", "id": c.id, "name": c.name, "input": {}}}),
        );
        send_ev(
            tx,
            json!({"type": "content_block_delta", "index": i, "delta": {"type": "input_json_delta", "partial_json": partial}}),
        );
        send_ev(tx, json!({"type": "content_block_stop", "index": i}));
    }
}

pub fn emit_cited_sse(tx: &SseTx, start_idx: usize, blocks: &[CitedTextBlock]) -> usize {
    for (offset, b) in blocks.iter().enumerate() {
        let idx = start_idx + offset;
        let cb = if b.citations.is_empty() {
            json!({"type": "text", "text": ""})
        } else {
            json!({"type": "text", "text": "", "citations": []})
        };
        send_ev(
            tx,
            json!({"type": "content_block_start", "index": idx, "content_block": cb}),
        );
        for cite in &b.citations {
            send_ev(
                tx,
                json!({"type": "content_block_delta", "index": idx, "delta": {"type": "citations_delta", "citation": cite}}),
            );
        }
        send_ev(
            tx,
            json!({"type": "content_block_delta", "index": idx, "delta": {"type": "text_delta", "text": b.text}}),
        );
        send_ev(tx, json!({"type": "content_block_stop", "index": idx}));
    }
    start_idx + blocks.len()
}

fn anthropic_loop_break_response(
    req_id: &str,
    msg_id: &str,
    model: &str,
    message: &str,
    stream: bool,
) -> Response {
    let resp = if !stream {
        Json(json!({"id": msg_id, "type": "message", "role": "assistant", "model": model, "content": [{ "type": "text", "text": message }], "stop_reason": "end_turn", "stop_sequence": null, "usage": { "input_tokens": 0, "output_tokens": 0, "cache_read_input_tokens": 0 }})).into_response()
    } else {
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<Result<Event, Infallible>>();
        send_ev(
            &tx,
            json!({"type": "message_start", "message": {"id": msg_id, "type": "message", "role": "assistant", "model": model, "content": [], "stop_reason": null, "usage": {"input_tokens": 0, "output_tokens": 0}}}),
        );
        emit_cited_sse(
            &tx,
            0,
            &[CitedTextBlock {
                text: message.into(),
                citations: vec![],
            }],
        );
        send_ev(
            &tx,
            json!({"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": null}, "usage": {"output_tokens": 0}}),
        );
        send_ev(&tx, json!({"type": "message_stop"}));
        Sse::new(UnboundedReceiverStream::new(rx))
            .keep_alive(KeepAlive::default())
            .into_response()
    };
    with_req_id(resp, req_id)
}

pub async fn handle_anthropic_count_tokens(
    State(ctx): State<Arc<ServingContext>>,
    Json(body): Json<Value>,
) -> Result<Json<Value>, ApiError> {
    let msgs = body
        .get("messages")
        .ok_or_else(|| ApiError::invalid_request("missing 'messages'"))?;
    let prep = prepare_anthropic_prompt(&ctx, &body, msgs, false)?;
    Ok(Json(json!({ "input_tokens": prep.prompt_tokens.len() })))
}
