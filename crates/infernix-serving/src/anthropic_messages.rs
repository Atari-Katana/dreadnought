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

use crate::error::{ApiError, next_id};
use crate::openai_chat::{build_sampling_from_body, build_stop_policy};
use crate::prompt_bridge::ServingContext;

fn stop_reason_anthropic(r: FinishReason) -> &'static str {
    match r {
        FinishReason::Length => "max_tokens",
        FinishReason::ToolCalls => "tool_use",
        FinishReason::Stop | FinishReason::Cancelled | FinishReason::None | FinishReason::Error => {
            "end_turn"
        }
    }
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
    let (mut prompt_tokens, _) = ctx
        .encode_messages(msgs, true)
        .map_err(|e| e.into_anthropic(req_id.clone()))?;
    if let Some(sys) = body.get("system").and_then(Value::as_str)
        && !sys.is_empty()
    {
        let mut sys_ids = ctx
            .encode_prompt_text(&format!("<|im_start|>system\n{sys}<|im_end|>\n"))
            .map_err(|e| e.into_anthropic(req_id.clone()))?;
        sys_ids.extend_from_slice(&prompt_tokens);
        prompt_tokens = sys_ids;
    }

    let max_tokens = body
        .get("max_tokens")
        .and_then(Value::as_u64)
        .ok_or_else(|| {
            ApiError::invalid_request("Anthropic API requires 'max_tokens'")
                .into_anthropic(req_id.clone())
        })? as u32;
    let stream_flag = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let sampling = build_sampling_from_body(&body, &ctx.options, false)
        .map_err(|e| e.into_anthropic(req_id.clone()))?;
    let stop = build_stop_policy(&ctx, &body);

    let req = GenerationRequest {
        prompt_tokens,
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

    let msg_id = next_id("msg");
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
        let mut resp = Json(json!({
            "id": msg_id,
            "type": "message",
            "role": "assistant",
            "model": ctx.model_id,
            "content": [{ "type": "text", "text": text }],
            "stop_reason": stop_reason_anthropic(res.finish_reason),
            "stop_sequence": null,
            "usage": {
                "input_tokens": res.prompt_tokens,
                "output_tokens": res.completion_tokens,
                "cache_read_input_tokens": res.cached_prefix_tokens,
            }
        }))
        .into_response();
        if let Ok(hv) = HeaderValue::from_str(&req_id) {
            resp.headers_mut().insert("request-id", hv);
        }
        return Ok(resp);
    }

    let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<Result<Event, Infallible>>();
    let ctx_s = Arc::clone(&ctx);
    let mid = msg_id.clone();
    let in_toks = req.prompt_tokens.len();
    tokio::task::spawn_blocking(move || {
        let _ = tx.send(Ok(Event::default().event("message_start").data(
            json!({
                "type": "message_start",
                "message": {
                    "id": mid,
                    "type": "message",
                    "role": "assistant",
                    "model": ctx_s.model_id,
                    "content": [],
                    "stop_reason": null,
                    "usage": { "input_tokens": in_toks, "output_tokens": 0 }
                }
            })
            .to_string(),
        )));
        let _ = tx.send(Ok(Event::default().event("content_block_start").data(
            json!({
                "type": "content_block_start",
                "index": 0,
                "content_block": { "type": "text", "text": "" }
            })
            .to_string(),
        )));

        let tx_t = tx.clone();
        let ctx_t = Arc::clone(&ctx_s);
        let cb: Box<dyn FnMut(infernix_runtime::types::GenerationTokenEvent) + Send> =
            Box::new(move |ev| {
                let piece = ctx_t.decode_one_token(ev.token_id);
                let _ = tx_t.send(Ok(Event::default().event("content_block_delta").data(
                    json!({
                        "type": "content_block_delta",
                        "index": 0,
                        "delta": { "type": "text_delta", "text": piece }
                    })
                    .to_string(),
                )));
            });

        if let Ok(h) = ctx_s.engine.submit(req, Some(cb))
            && let Ok(res) = h.wait()
        {
            ctx_s
                .metrics
                .record_done(res.prompt_tokens, res.completion_tokens);
            let _ = tx.send(Ok(Event::default()
                .event("content_block_stop")
                .data(json!({ "type": "content_block_stop", "index": 0 }).to_string())));
            let _ = tx.send(Ok(Event::default().event("message_delta").data(
                json!({
                    "type": "message_delta",
                    "delta": { "stop_reason": stop_reason_anthropic(res.finish_reason), "stop_sequence": null },
                    "usage": { "output_tokens": res.completion_tokens }
                })
                .to_string(),
            )));
            let _ = tx.send(Ok(Event::default()
                .event("message_stop")
                .data(json!({ "type": "message_stop" }).to_string())));
        }
    });

    let mut resp = Sse::new(UnboundedReceiverStream::new(rx))
        .keep_alive(KeepAlive::default())
        .into_response();
    if let Ok(hv) = HeaderValue::from_str(&req_id) {
        resp.headers_mut().insert("request-id", hv);
    }
    Ok(resp)
}

pub async fn handle_anthropic_count_tokens(
    State(ctx): State<Arc<ServingContext>>,
    Json(body): Json<Value>,
) -> Result<Json<Value>, ApiError> {
    let msgs = body
        .get("messages")
        .ok_or_else(|| ApiError::invalid_request("missing 'messages'"))?;
    let (toks, _) = ctx.encode_messages(msgs, false)?;
    Ok(Json(json!({ "input_tokens": toks.len() })))
}
