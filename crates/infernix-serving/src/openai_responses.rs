//! OpenAI Responses API (`/v1/responses`, `/v1/responses/{id}`, `/cancel`, `/input_items`,
//! `/input_tokens`, `/compact`, GET 426 WebSocket rejection).

use std::convert::Infallible;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use axum::Json;
use axum::extract::{Path, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use infernix_runtime::types::{FinishReason, GenerationRequest};
use serde_json::{Value, json};
use tokio_stream::wrappers::UnboundedReceiverStream;

use crate::auth_cors::requests_websocket;
use crate::error::{ApiError, next_id};
use crate::metrics::unix_time_secs;
use crate::openai_chat::{build_sampling_from_body, build_stop_policy};
use crate::prompt_bridge::ServingContext;
use crate::responses_store::StoredResponse;
use crate::tool_calls::{ParsedToolCall, ToolLoopGuard, extract_tool_names, parse_tool_calls};

pub(crate) fn extract_responses_input(body: &Value) -> Result<Vec<Value>, ApiError> {
    let Some(inp) = body.get("input") else {
        return Err(ApiError::invalid_request("missing 'input' field"));
    };
    match inp {
        Value::String(s) => Ok(vec![json!({ "role": "user", "content": s })]),
        Value::Array(items) => Ok(items.clone()),
        _ => Err(ApiError::invalid_request(
            "'input' must be a string or array",
        )),
    }
}

pub(crate) fn encode_responses_prompt(
    ctx: &ServingContext,
    body: &Value,
    input_items: &[Value],
    tools_val: Option<&Value>,
    add_gen: bool,
) -> Result<Vec<i32>, ApiError> {
    let mut msgs = Vec::with_capacity(input_items.len() + 1);
    if let Some(inst) = body
        .get("instructions")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    {
        msgs.push(json!({ "role": "system", "content": inst }));
    }
    msgs.extend(input_items.iter().cloned());
    Ok(ctx
        .encode_messages_with_tools(&Value::Array(msgs), tools_val, add_gen)?
        .0)
}

pub async fn handle_responses_get_upgrade(headers: HeaderMap) -> Response {
    if !requests_websocket(&headers) {
        return ApiError::not_found("not found").into_response();
    }
    ApiError {
        status: StatusCode::UPGRADE_REQUIRED,
        error_type: "invalid_request_error",
        code: "websocket_not_supported",
        message: "the Responses WebSocket mode is not supported: send POST /v1/responses over HTTP"
            .into(),
        anthropic: false,
        request_id: None,
    }
    .into_response()
}

pub async fn handle_responses_create(
    State(ctx): State<Arc<ServingContext>>,
    Json(body): Json<Value>,
) -> Result<Response, ApiError> {
    ctx.require_generation()?;
    let input_items = extract_responses_input(&body)?;
    let stream_flag = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let (resp_id, created) = (next_id("resp"), unix_time_secs());

    let guard = ToolLoopGuard::default();
    if let Some(det) = guard.check_body(&body, "input") {
        return Ok(responses_loop_break_response(
            &resp_id,
            created,
            &ctx.model_id,
            &det.message,
            stream_flag,
        ));
    }

    let tools_val = body.get("tools");
    let tool_names = extract_tool_names(tools_val);
    let has_tools = !tool_names.is_empty();
    let mut prompt_tokens = encode_responses_prompt(&ctx, &body, &input_items, tools_val, true)?;
    if let Some(prev_id) = body.get("previous_response_id").and_then(Value::as_str) {
        let gs = ctx.lock_responses()?;
        let prev = gs.get(prev_id).ok_or_else(|| {
            ApiError::not_found(format!("previous_response_id '{prev_id}' not found"))
        })?;
        let mut combined = prev.prompt_tokens.clone();
        combined.extend_from_slice(&prev.output_tokens);
        combined.extend_from_slice(&prompt_tokens);
        prompt_tokens = combined;
    }

    let max_tokens = match body.get("max_output_tokens") {
        None | Some(Value::Null) => {
            infernix_core::tuning::active_tuning()
                .serving
                .default_max_completion_tokens
        }
        Some(v) => v
            .as_u64()
            .and_then(|n| u32::try_from(n).ok())
            .ok_or_else(|| ApiError::invalid_request("'max_output_tokens' must fit in u32"))?,
    };
    let store_flag = body.get("store").and_then(Value::as_bool).unwrap_or(true);
    let req = GenerationRequest {
        prompt_tokens: prompt_tokens.clone(),
        max_tokens,
        sampling: build_sampling_from_body(&body, &ctx.options, false)?,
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
            .map_err(|e| ApiError::internal(format!("worker panicked: {e}")))?
            .map_err(|e| {
                ctx.metrics.record_failed(false);
                ApiError::invalid_request(e.to_string())
            })?;
        ctx.metrics
            .record_done(res.prompt_tokens, res.completion_tokens);
        let text = ctx.decode_tokens(&res.tokens);
        let parsed = parse_tool_calls(&text, has_tools, &tool_names, "call");
        let (output, is_incomplete) = if let Some(det) =
            guard.check_with_generated(&body, "input", &parsed.tool_calls)
        {
            (format_openai_responses_output(&det.message, &[]), false)
        } else if !parsed.tool_calls.is_empty() && res.finish_reason != FinishReason::Cancelled {
            (
                format_openai_responses_output(&parsed.text, &parsed.tool_calls),
                res.finish_reason == FinishReason::Length,
            )
        } else {
            (
                format_openai_responses_output(&parsed.text, &[]),
                res.finish_reason == FinishReason::Length,
            )
        };
        let mut payload = json!({
            "id": resp_id,
            "object": "response",
            "created_at": created,
            "status": if is_incomplete { "incomplete" } else { "completed" },
            "model": ctx.model_id,
            "output": output,
            "usage": {
                "input_tokens": res.prompt_tokens,
                "output_tokens": res.completion_tokens,
                "total_tokens": res.prompt_tokens + res.completion_tokens,
            }
        });
        if is_incomplete {
            payload["incomplete_details"] = json!({"reason": "max_output_tokens"});
        }
        if store_flag {
            let approx_bytes =
                payload.to_string().len() + (prompt_tokens.len() + res.tokens.len()) * 4;
            ctx.lock_responses()?.insert(StoredResponse {
                id: resp_id,
                payload: payload.clone(),
                input_items,
                prompt_tokens,
                output_tokens: res.tokens,
                approx_bytes,
            });
        }
        return Ok(Json(payload).into_response());
    }

    let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<Result<Event, Infallible>>();
    let (ctx_s, rid) = (Arc::clone(&ctx), resp_id.clone());
    tokio::task::spawn_blocking(move || {
        let seq = Arc::new(AtomicU64::new(0));
        let send_seq = |ev: &str, mut v: Value| {
            v["sequence_number"] = json!(seq.fetch_add(1, Ordering::Relaxed));
            let _ = tx.send(Ok(Event::default().event(ev).data(v.to_string())));
        };
        send_seq(
            "response.created",
            json!({ "type": "response.created", "response": { "id": rid, "status": "in_progress" } }),
        );
        send_seq(
            "response.in_progress",
            json!({ "type": "response.in_progress", "response": { "id": rid, "status": "in_progress" } }),
        );
        let streamed_msg_id = (!has_tools).then(|| next_id("msg"));
        if let Some(mid) = &streamed_msg_id {
            send_seq(
                "response.output_item.added",
                json!({"type": "response.output_item.added", "output_index": 0, "item": {"id": mid, "type": "message", "status": "in_progress", "role": "assistant", "content": []}}),
            );
            send_seq(
                "response.content_part.added",
                json!({"type": "response.content_part.added", "item_id": mid, "output_index": 0, "content_index": 0, "part": {"type": "output_text", "text": "", "annotations": []}}),
            );
        }
        let dec = crate::stream_decode::StreamTokenDecoder::new_shared(ctx_s.tokenizer.clone());
        let cb: Option<Box<dyn FnMut(infernix_runtime::types::GenerationTokenEvent) + Send>> = streamed_msg_id.as_ref().map(|mid| {
            let (tx_t, dec_t, seq_t, mid_t) = (tx.clone(), Arc::clone(&dec), Arc::clone(&seq), mid.clone());
            Box::new(move |ev: infernix_runtime::types::GenerationTokenEvent| {
                let delta = crate::stream_decode::StreamTokenDecoder::push_shared(&dec_t, ev.token_id);
                if !delta.is_empty() {
                    let n = seq_t.fetch_add(1, Ordering::Relaxed);
                    let _ = tx_t.send(Ok(Event::default().event("response.output_text.delta").data(
                        json!({"type": "response.output_text.delta", "sequence_number": n, "item_id": mid_t, "output_index": 0, "content_index": 0, "delta": delta}).to_string()
                    )));
                }
            }) as Box<dyn FnMut(_) + Send>
        });

        match ctx_s.engine.submit(req, cb) {
            Ok(h) => match h.wait() {
                Ok(res) => {
                    ctx_s
                        .metrics
                        .record_done(res.prompt_tokens, res.completion_tokens);
                    let full = ctx_s.decode_tokens(&res.tokens);
                    let mut is_incomplete = res.finish_reason == FinishReason::Length;
                    let mut cur_seq = seq.load(Ordering::Relaxed);
                    let output = if has_tools {
                        let p = parse_tool_calls(&full, true, &tool_names, "call");
                        if let Some(det) = guard.check_with_generated(&body, "input", &p.tool_calls)
                        {
                            is_incomplete = false;
                            emit_sse_with_seq(&tx, &mut cur_seq, &det.message, &[])
                        } else if !p.tool_calls.is_empty()
                            && res.finish_reason != FinishReason::Cancelled
                        {
                            emit_sse_with_seq(&tx, &mut cur_seq, &p.text, &p.tool_calls)
                        } else {
                            emit_sse_with_seq(&tx, &mut cur_seq, &p.text, &[])
                        }
                    } else {
                        let mid = streamed_msg_id.unwrap_or_else(|| next_id("msg"));
                        let tail = crate::stream_decode::StreamTokenDecoder::finish_shared(&dec);
                        if !tail.is_empty() {
                            send_seq(
                                "response.output_text.delta",
                                json!({"type": "response.output_text.delta", "item_id": mid, "output_index": 0, "content_index": 0, "delta": tail}),
                            );
                        }
                        let item = json!({"id": mid, "type": "message", "status": "completed", "role": "assistant", "content": [{"type": "output_text", "text": full, "annotations": []}]});
                        seq.store(cur_seq, Ordering::Relaxed);
                        send_seq(
                            "response.output_text.done",
                            json!({"type": "response.output_text.done", "item_id": mid, "output_index": 0, "content_index": 0, "text": full}),
                        );
                        send_seq(
                            "response.content_part.done",
                            json!({"type": "response.content_part.done", "item_id": mid, "output_index": 0, "content_index": 0, "part": {"type": "output_text", "text": full, "annotations": []}}),
                        );
                        send_seq(
                            "response.output_item.done",
                            json!({"type": "response.output_item.done", "output_index": 0, "item": item}),
                        );
                        cur_seq = seq.load(Ordering::Relaxed);
                        vec![item]
                    };
                    seq.store(cur_seq, Ordering::Relaxed);
                    let mut payload = json!({
                        "id": rid, "object": "response", "created_at": created,
                        "status": if is_incomplete { "incomplete" } else { "completed" },
                        "model": ctx_s.model_id, "output": output,
                        "usage": { "input_tokens": res.prompt_tokens, "output_tokens": res.completion_tokens, "total_tokens": res.prompt_tokens + res.completion_tokens }
                    });
                    if is_incomplete {
                        payload["incomplete_details"] = json!({"reason": "max_output_tokens"});
                    }
                    if store_flag && let Ok(mut store) = ctx_s.lock_responses() {
                        let approx_bytes = payload.to_string().len()
                            + (prompt_tokens.len() + res.tokens.len()) * 4;
                        store.insert(StoredResponse {
                            id: rid,
                            payload: payload.clone(),
                            input_items,
                            prompt_tokens,
                            output_tokens: res.tokens,
                            approx_bytes,
                        });
                    }
                    let ev_name = if is_incomplete {
                        "response.incomplete"
                    } else {
                        "response.completed"
                    };
                    send_seq(ev_name, json!({ "type": ev_name, "response": payload }));
                }
                Err(e) => {
                    ctx_s.metrics.record_failed(false);
                    send_seq(
                        "response.failed",
                        json!({"type": "response.failed", "error": {"message": e.to_string()}}),
                    );
                }
            },
            Err(e) => {
                ctx_s.metrics.record_rejected();
                send_seq(
                    "response.failed",
                    json!({"type": "response.failed", "error": {"message": e.to_string()}}),
                );
            }
        }
    });

    Ok(Sse::new(UnboundedReceiverStream::new(rx))
        .keep_alive(KeepAlive::default())
        .into_response())
}

pub fn format_openai_responses_output(text: &str, calls: &[ParsedToolCall]) -> Vec<Value> {
    let mut out = Vec::new();
    if !text.is_empty() || calls.is_empty() {
        out.push(json!({"id": next_id("msg"), "type": "message", "status": "completed", "role": "assistant", "content": [{"type": "output_text", "text": text, "annotations": []}]}));
    }
    for c in calls {
        out.push(json!({"id": next_id("fc"), "type": "function_call", "status": "completed", "call_id": c.id, "name": c.name, "arguments": c.arguments_json}));
    }
    out
}

pub fn emit_responses_sse_output(
    tx: &tokio::sync::mpsc::UnboundedSender<Result<Event, Infallible>>,
    text: &str,
    calls: &[ParsedToolCall],
) -> Vec<Value> {
    let mut seq = 0u64;
    emit_sse_with_seq(tx, &mut seq, text, calls)
}

fn emit_sse_with_seq(
    tx: &tokio::sync::mpsc::UnboundedSender<Result<Event, Infallible>>,
    seq: &mut u64,
    text: &str,
    calls: &[ParsedToolCall],
) -> Vec<Value> {
    let output = format_openai_responses_output(text, calls);
    let mut idx = 0usize;
    let mut send = |mut v: Value| {
        let ev = v["type"].as_str().unwrap_or("").to_owned();
        v["sequence_number"] = json!(*seq);
        *seq += 1;
        let _ = tx.send(Ok(Event::default().event(ev).data(v.to_string())));
    };
    if !text.is_empty() || calls.is_empty() {
        let mid = output[0]["id"].as_str().unwrap_or("");
        send(
            json!({"type": "response.output_item.added", "output_index": idx, "item": {"id": mid, "type": "message", "status": "in_progress", "role": "assistant", "content": []}}),
        );
        send(
            json!({"type": "response.content_part.added", "item_id": mid, "output_index": idx, "content_index": 0, "part": {"type": "output_text", "text": "", "annotations": []}}),
        );
        if !text.is_empty() {
            send(
                json!({"type": "response.output_text.delta", "item_id": mid, "output_index": idx, "content_index": 0, "delta": text}),
            );
        }
        send(
            json!({"type": "response.output_text.done", "item_id": mid, "output_index": idx, "content_index": 0, "text": text}),
        );
        send(
            json!({"type": "response.content_part.done", "item_id": mid, "output_index": idx, "content_index": 0, "part": {"type": "output_text", "text": text, "annotations": []}}),
        );
        send(json!({"type": "response.output_item.done", "output_index": idx, "item": output[0]}));
        idx += 1;
    }
    let start = usize::from(!text.is_empty() || calls.is_empty());
    for (i, c) in calls.iter().enumerate() {
        let item = &output[start + i];
        let fid = item["id"].as_str().unwrap_or("");
        send(
            json!({"type": "response.output_item.added", "output_index": idx, "item": {"id": fid, "type": "function_call", "status": "in_progress", "call_id": c.id, "name": c.name, "arguments": ""}}),
        );
        send(
            json!({"type": "response.function_call_arguments.delta", "item_id": fid, "output_index": idx, "delta": c.arguments_json}),
        );
        send(
            json!({"type": "response.function_call_arguments.done", "item_id": fid, "output_index": idx, "name": c.name, "arguments": c.arguments_json}),
        );
        send(json!({"type": "response.output_item.done", "output_index": idx, "item": item}));
        idx += 1;
    }
    output
}

fn responses_loop_break_response(
    resp_id: &str,
    created: u64,
    model: &str,
    message: &str,
    stream: bool,
) -> Response {
    let payload = json!({"id": resp_id, "object": "response", "created_at": created, "status": "completed", "model": model, "output": format_openai_responses_output(message, &[]), "usage": { "input_tokens": 0, "output_tokens": 0, "total_tokens": 0 }});
    if !stream {
        return Json(payload).into_response();
    }
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<Result<Event, Infallible>>();
    let _ = tx.send(Ok(Event::default().event("response.created").data(json!({ "type": "response.created", "sequence_number": 0, "response": { "id": resp_id, "status": "in_progress" } }).to_string())));
    let _ = tx.send(Ok(Event::default()
        .event("response.output_text.delta")
        .data(
            json!({ "type": "response.output_text.delta", "sequence_number": 1, "delta": message })
                .to_string(),
        )));
    let _ = tx.send(Ok(Event::default().event("response.completed").data(
        json!({ "type": "response.completed", "sequence_number": 2, "response": payload })
            .to_string(),
    )));
    Sse::new(UnboundedReceiverStream::new(rx))
        .keep_alive(KeepAlive::default())
        .into_response()
}

pub async fn handle_response_get(
    State(ctx): State<Arc<ServingContext>>,
    Path(id): Path<String>,
) -> Result<Json<Value>, ApiError> {
    let guard = ctx.lock_responses()?;
    let rec = guard
        .get(&id)
        .ok_or_else(|| ApiError::not_found(format!("response '{id}' not found")))?;
    Ok(Json(rec.payload.clone()))
}

pub async fn handle_response_delete(
    State(ctx): State<Arc<ServingContext>>,
    Path(id): Path<String>,
) -> Result<Json<Value>, ApiError> {
    if !ctx.lock_responses()?.delete(&id) {
        return Err(ApiError::not_found(format!("response '{id}' not found")));
    }
    Ok(Json(
        json!({ "id": id, "object": "response", "deleted": true }),
    ))
}

pub async fn handle_response_input_items(
    State(ctx): State<Arc<ServingContext>>,
    Path(id): Path<String>,
) -> Result<Json<Value>, ApiError> {
    let guard = ctx.lock_responses()?;
    let rec = guard
        .get(&id)
        .ok_or_else(|| ApiError::not_found(format!("response '{id}' not found")))?;
    Ok(Json(json!({ "object": "list", "data": rec.input_items })))
}

pub async fn handle_response_cancel(
    State(ctx): State<Arc<ServingContext>>,
    Path(id): Path<String>,
) -> Result<Json<Value>, ApiError> {
    let payload = ctx
        .lock_responses()?
        .mark_cancelled(&id)
        .ok_or_else(|| ApiError::not_found(format!("response '{id}' not found")))?;
    Ok(Json(payload))
}

pub async fn handle_response_input_tokens(
    State(ctx): State<Arc<ServingContext>>,
    Json(body): Json<Value>,
) -> Result<Json<Value>, ApiError> {
    let items = extract_responses_input(&body)?;
    let toks = encode_responses_prompt(&ctx, &body, &items, body.get("tools"), false)?;
    Ok(Json(
        json!({ "object": "response.input_tokens", "input_tokens": toks.len() }),
    ))
}

pub async fn handle_response_compact(
    State(ctx): State<Arc<ServingContext>>,
    Json(body): Json<Value>,
) -> Result<Json<Value>, ApiError> {
    crate::compact::compact_responses(ctx, body).await
}
