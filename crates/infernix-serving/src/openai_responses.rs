//! OpenAI Responses API (`/v1/responses`, `/v1/responses/{id}`, `/cancel`, `/input_items`,
//! `/input_tokens`, `/compact`, GET 426 WebSocket rejection).

use std::convert::Infallible;
use std::sync::Arc;

use axum::Json;
use axum::extract::{Path, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use infernix_runtime::types::GenerationRequest;
use serde_json::{Value, json};
use tokio_stream::wrappers::UnboundedReceiverStream;

use crate::auth_cors::requests_websocket;
use crate::error::{ApiError, next_id};
use crate::metrics::unix_time_secs;
use crate::openai_chat::{build_sampling_from_body, build_stop_policy};
use crate::prompt_bridge::{ServingContext, extract_text};
use crate::responses_store::StoredResponse;

fn extract_responses_input(body: &Value) -> Result<(Vec<Value>, String), ApiError> {
    let Some(inp) = body.get("input") else {
        return Err(ApiError::invalid_request("missing 'input' field"));
    };
    match inp {
        Value::String(s) => {
            let item = json!({ "role": "user", "content": s });
            Ok((vec![item], s.clone()))
        }
        Value::Array(items) => {
            let mut text = String::new();
            for it in items {
                let role = it.get("role").and_then(Value::as_str).unwrap_or("user");
                let c = it.get("content").map(extract_text).unwrap_or_default();
                text.push_str(&format!("<|im_start|>{role}\n{c}<|im_end|>\n"));
            }
            text.push_str("<|im_start|>assistant\n");
            Ok((items.clone(), text))
        }
        _ => Err(ApiError::invalid_request(
            "'input' must be a string or array",
        )),
    }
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
    let (input_items, prompt_str) = extract_responses_input(&body)?;
    let mut prompt_tokens = ctx.encode_prompt_text(&prompt_str)?;
    if let Some(prev_id) = body.get("previous_response_id").and_then(Value::as_str) {
        let guard = ctx.responses.lock().unwrap();
        let prev = guard.get(prev_id).ok_or_else(|| {
            ApiError::not_found(format!("previous_response_id '{prev_id}' not found"))
        })?;
        let mut combined = prev.prompt_tokens.clone();
        combined.extend_from_slice(&prev.output_tokens);
        combined.extend_from_slice(&prompt_tokens);
        prompt_tokens = combined;
    }

    let max_tokens = body
        .get("max_output_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(128) as u32;
    let stream_flag = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let sampling = build_sampling_from_body(&body, &ctx.options, false)?;
    let stop = build_stop_policy(&ctx, &body);
    let store_flag = body.get("store").and_then(Value::as_bool).unwrap_or(true);

    let req = GenerationRequest {
        prompt_tokens: prompt_tokens.clone(),
        max_tokens,
        sampling,
        stop,
        decision: false,
        allow_prefix_reuse: ctx.options.allow_prefix_reuse,
        apply_ablate: None,
        tokenizer: ctx.tokenizer.clone(),
        compiled_grammar: None,
        ..GenerationRequest::greedy(Vec::new(), 0)
    };

    let resp_id = next_id("resp");
    let created = unix_time_secs();

    if !stream_flag {
        let eng = Arc::clone(&ctx.engine);
        let res = tokio::task::spawn_blocking(move || eng.generate(req))
            .await
            .map_err(|e| ApiError::internal(format!("worker panicked: {e}")))?
            .map_err(|e| ApiError::invalid_request(e.to_string()))?;
        ctx.metrics
            .record_done(res.prompt_tokens, res.completion_tokens);
        let text = ctx.decode_tokens(&res.tokens);
        let payload = json!({
            "id": resp_id,
            "object": "response",
            "created_at": created,
            "status": "completed",
            "model": ctx.model_id,
            "output": [{
                "id": next_id("msg"),
                "type": "message",
                "status": "completed",
                "role": "assistant",
                "content": [{ "type": "output_text", "text": text, "annotations": [] }]
            }],
            "usage": {
                "input_tokens": res.prompt_tokens,
                "output_tokens": res.completion_tokens,
                "total_tokens": res.prompt_tokens + res.completion_tokens,
            }
        });
        if store_flag {
            let approx_bytes =
                payload.to_string().len() + (prompt_tokens.len() + res.tokens.len()) * 4;
            ctx.responses.lock().unwrap().insert(StoredResponse {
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
    let ctx_s = Arc::clone(&ctx);
    let rid = resp_id.clone();
    tokio::task::spawn_blocking(move || {
        let _ = tx.send(Ok(Event::default()
            .event("response.created")
            .data(json!({ "type": "response.created", "response": { "id": rid, "status": "in_progress" } }).to_string())));

        let tx_t = tx.clone();
        let ctx_t = Arc::clone(&ctx_s);
        let cb: Box<dyn FnMut(infernix_runtime::types::GenerationTokenEvent) + Send> =
            Box::new(move |ev| {
                let delta = ctx_t.decode_one_token(ev.token_id);
                let _ = tx_t.send(Ok(Event::default()
                    .event("response.output_text.delta")
                    .data(
                        json!({ "type": "response.output_text.delta", "delta": delta }).to_string(),
                    )));
            });

        if let Ok(h) = ctx_s.engine.submit(req, Some(cb))
            && let Ok(res) = h.wait()
        {
            ctx_s
                .metrics
                .record_done(res.prompt_tokens, res.completion_tokens);
            let full = ctx_s.decode_tokens(&res.tokens);
            let payload = json!({
                "id": rid,
                "object": "response",
                "created_at": created,
                "status": "completed",
                "model": ctx_s.model_id,
                "output": [{
                    "id": next_id("msg"),
                    "type": "message",
                    "status": "completed",
                    "role": "assistant",
                    "content": [{ "type": "output_text", "text": full, "annotations": [] }]
                }],
                "usage": {
                    "input_tokens": res.prompt_tokens,
                    "output_tokens": res.completion_tokens,
                    "total_tokens": res.prompt_tokens + res.completion_tokens,
                }
            });
            if store_flag {
                let approx_bytes =
                    payload.to_string().len() + (prompt_tokens.len() + res.tokens.len()) * 4;
                ctx_s.responses.lock().unwrap().insert(StoredResponse {
                    id: rid,
                    payload: payload.clone(),
                    input_items,
                    prompt_tokens,
                    output_tokens: res.tokens,
                    approx_bytes,
                });
            }
            let _ = tx.send(Ok(Event::default().event("response.completed").data(
                json!({ "type": "response.completed", "response": payload }).to_string(),
            )));
        }
    });

    Ok(Sse::new(UnboundedReceiverStream::new(rx))
        .keep_alive(KeepAlive::default())
        .into_response())
}

pub async fn handle_response_get(
    State(ctx): State<Arc<ServingContext>>,
    Path(id): Path<String>,
) -> Result<Json<Value>, ApiError> {
    let guard = ctx.responses.lock().unwrap();
    let rec = guard
        .get(&id)
        .ok_or_else(|| ApiError::not_found(format!("response '{id}' not found")))?;
    Ok(Json(rec.payload.clone()))
}

pub async fn handle_response_delete(
    State(ctx): State<Arc<ServingContext>>,
    Path(id): Path<String>,
) -> Result<Json<Value>, ApiError> {
    if !ctx.responses.lock().unwrap().delete(&id) {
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
    let guard = ctx.responses.lock().unwrap();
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
        .responses
        .lock()
        .unwrap()
        .mark_cancelled(&id)
        .ok_or_else(|| ApiError::not_found(format!("response '{id}' not found")))?;
    Ok(Json(payload))
}

pub async fn handle_response_input_tokens(
    State(ctx): State<Arc<ServingContext>>,
    Json(body): Json<Value>,
) -> Result<Json<Value>, ApiError> {
    let (_, prompt_str) = extract_responses_input(&body)?;
    let toks = ctx.encode_prompt_text(&prompt_str)?;
    Ok(Json(
        json!({ "object": "response.input_tokens", "input_tokens": toks.len() }),
    ))
}

pub async fn handle_response_compact(
    State(ctx): State<Arc<ServingContext>>,
    Json(body): Json<Value>,
) -> Result<Json<Value>, ApiError> {
    let (items, _) = extract_responses_input(&body)?;
    Ok(Json(json!({
        "id": next_id("cmp"),
        "object": "response.compaction",
        "model": ctx.model_id,
        "output": items,
    })))
}
