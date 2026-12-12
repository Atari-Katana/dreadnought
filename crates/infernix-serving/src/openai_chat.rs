//! OpenAI Chat Completions handler (`POST /v1/chat/completions`, SSE streaming + sync JSON,
//! structured output constraints, sampling resolution, usage telemetry).

use std::convert::Infallible;
use std::sync::Arc;

use axum::Json;
use axum::extract::State;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use infernix_product::serve_options::ServeOptions;
use infernix_runtime::sampling::resolve_sampling;
use infernix_runtime::types::{
    FinishReason, GenerationRequest, ModelSamplingDefaults, ResolvedSamplingParameters,
    SamplingMode, SamplingOverrides, StopPolicy,
};
use infernix_text::grammar::OutputConstraint;
use serde_json::{Value, json};
use tokio_stream::wrappers::UnboundedReceiverStream;

use crate::error::{ApiError, next_id};
use crate::metrics::unix_time_secs;
use crate::prompt_bridge::ServingContext;
use crate::tool_calls::{ParsedToolCall, ToolLoopGuard, extract_tool_names, parse_tool_calls};

pub fn finish_reason_openai(r: FinishReason) -> &'static str {
    match r {
        FinishReason::Stop | FinishReason::Cancelled => "stop",
        FinishReason::Length => "length",
        FinishReason::ToolCalls => "tool_calls",
        FinishReason::None | FinishReason::Error => "stop",
    }
}

pub fn parse_response_format(body: &Value) -> Result<Option<OutputConstraint>, ApiError> {
    let Some(rf) = body.get("response_format") else {
        return Ok(None);
    };
    let kind = rf
        .get("type")
        .and_then(Value::as_str)
        .ok_or_else(|| ApiError::invalid_request("response_format missing 'type'"))?;
    match kind {
        "text" => Ok(None),
        "json_object" => Ok(Some(OutputConstraint::JsonObject)),
        "json_schema" => Ok(Some(OutputConstraint::JsonSchema(
            rf.get("json_schema")
                .and_then(|j| j.get("schema"))
                .ok_or_else(|| ApiError::invalid_request("json_schema missing 'schema'"))?
                .to_string(),
        ))),
        "regex" => Ok(Some(OutputConstraint::Regex(
            rf.get("regex")
                .and_then(Value::as_str)
                .ok_or_else(|| ApiError::invalid_request("regex format missing 'regex'"))?
                .to_owned(),
        ))),
        "choice" => {
            let arr = rf
                .get("choice")
                .and_then(Value::as_array)
                .ok_or_else(|| ApiError::invalid_request("choice format missing 'choice' array"))?;
            Ok(Some(OutputConstraint::Choice(
                arr.iter()
                    .filter_map(Value::as_str)
                    .map(str::to_owned)
                    .collect(),
            )))
        }
        "grammar" | "gbnf" => Ok(Some(OutputConstraint::Gbnf(
            rf.get("grammar")
                .and_then(Value::as_str)
                .ok_or_else(|| ApiError::invalid_request("grammar format missing 'grammar'"))?
                .to_owned(),
        ))),
        other => Err(ApiError::invalid_request(format!(
            "unsupported response_format type '{other}'"
        ))),
    }
}

pub fn build_sampling_from_body(
    body: &Value,
    opts: &ServeOptions,
    constrained: bool,
) -> Result<ResolvedSamplingParameters, ApiError> {
    let f = |k: &str| body.get(k).and_then(Value::as_f64).map(|v| v as f32);
    let top_k = match body.get("top_k") {
        None | Some(Value::Null) => None,
        Some(v) => Some(
            v.as_i64()
                .and_then(|n| i32::try_from(n).ok())
                .ok_or_else(|| ApiError::invalid_request("'top_k' must be an i32 integer"))?,
        ),
    };
    let ov = SamplingOverrides {
        temperature: f("temperature"),
        top_k,
        top_p: f("top_p"),
        min_p: f("min_p"),
        presence_penalty: f("presence_penalty"),
        frequency_penalty: f("frequency_penalty"),
        seed: body.get("seed").and_then(Value::as_u64),
    };
    let mut defaults = ModelSamplingDefaults::default();
    defaults.standard.temperature = 0.0;
    defaults.standard.top_p = 1.0;
    resolve_sampling(
        defaults,
        SamplingMode::Default,
        ov,
        constrained,
        false,
        opts.logits_dtype,
    )
    .map_err(|e| ApiError::invalid_request(e.to_string()))
}

pub fn build_stop_policy(ctx: &ServingContext, body: &Value) -> StopPolicy {
    let eos_tokens = ctx.engine.metadata().eos_token_id.into_iter().collect();
    let mut stop_sequences = Vec::new();
    let mut add = |s: &str| {
        if !s.is_empty()
            && let Ok(ids) = ctx.encode_prompt_text(s)
        {
            stop_sequences.push(ids);
        }
    };
    if let Some(sv) = body.get("stop") {
        if let Some(s) = sv.as_str() {
            add(s);
        } else if let Some(arr) = sv.as_array() {
            arr.iter().filter_map(Value::as_str).for_each(&mut add);
        }
    }
    StopPolicy {
        eos_tokens,
        stop_sequences,
        ignore_eos: body["ignore_eos"].as_bool().unwrap_or(false),
    }
}

pub async fn handle_chat_completions(
    State(ctx): State<Arc<ServingContext>>,
    Json(body): Json<Value>,
) -> Result<Response, ApiError> {
    ctx.require_generation()?;
    let msgs = body
        .get("messages")
        .ok_or_else(|| ApiError::invalid_request("missing 'messages' field"))?;
    let stream_flag = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let (cmpl_id, created, model) = (next_id("chatcmpl"), unix_time_secs(), ctx.model_id.clone());

    let guard = ToolLoopGuard::default();
    if let Some(det) = guard.check_body(&body, "messages") {
        return Ok(chat_loop_break_response(
            &cmpl_id,
            created,
            &model,
            &det.message,
            stream_flag,
        ));
    }

    let tools_val = body.get("tools");
    let tool_names = extract_tool_names(tools_val);
    let has_tools = !tool_names.is_empty();
    let (prompt_tokens, _) = ctx.encode_messages_with_tools(msgs, tools_val, true)?;
    let constraint = parse_response_format(&body)?;
    let compiled_grammar = constraint
        .as_ref()
        .map(|c| ctx.compile_constraint(c))
        .transpose()?;
    let max_tokens = match body
        .get("max_completion_tokens")
        .or_else(|| body.get("max_tokens"))
    {
        None | Some(Value::Null) => {
            infernix_core::tuning::active_tuning()
                .serving
                .default_max_completion_tokens
        }
        Some(v) => v
            .as_u64()
            .and_then(|n| u32::try_from(n).ok())
            .ok_or_else(|| ApiError::invalid_request("'max_tokens' must fit in u32"))?,
    };
    let req = GenerationRequest {
        prompt_tokens,
        max_tokens,
        sampling: build_sampling_from_body(&body, &ctx.options, compiled_grammar.is_some())?,
        stop: build_stop_policy(&ctx, &body),
        decision: false,
        allow_prefix_reuse: ctx.options.allow_prefix_reuse,
        apply_ablate: None,
        tokenizer: ctx.tokenizer.clone(),
        compiled_grammar,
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
        if let Some(det) = guard.check_with_generated(&body, "messages", &parsed.tool_calls) {
            return Ok(chat_sync_json(
                &cmpl_id,
                created,
                &model,
                json!({ "role": "assistant", "content": det.message }),
                FinishReason::Stop,
                (
                    res.prompt_tokens,
                    res.completion_tokens,
                    res.cached_prefix_tokens,
                ),
            ));
        }
        let emit_calls =
            !parsed.tool_calls.is_empty() && res.finish_reason != FinishReason::Cancelled;
        let (msg_val, eff_reason) = if emit_calls {
            let content = if parsed.text.is_empty() {
                Value::Null
            } else {
                Value::String(parsed.text)
            };
            let tc: Vec<Value> = parsed
                .tool_calls
                .iter()
                .map(|c| json!({"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments_json}}))
                .collect();
            let reason = if res.finish_reason == FinishReason::Length {
                FinishReason::Length
            } else {
                FinishReason::ToolCalls
            };
            (
                json!({ "role": "assistant", "content": content, "tool_calls": tc }),
                reason,
            )
        } else {
            (
                json!({ "role": "assistant", "content": parsed.text }),
                res.finish_reason,
            )
        };
        return Ok(chat_sync_json(
            &cmpl_id,
            created,
            &model,
            msg_val,
            eff_reason,
            (
                res.prompt_tokens,
                res.completion_tokens,
                res.cached_prefix_tokens,
            ),
        ));
    }

    let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<Result<Event, Infallible>>();
    let (ctx_stream, mid, cid) = (Arc::clone(&ctx), model.clone(), cmpl_id.clone());
    tokio::task::spawn_blocking(move || {
        send_chat_chunk(
            &tx,
            &cid,
            created,
            &mid,
            json!({"role": "assistant"}),
            None,
            None,
        );
        let cb: Option<Box<dyn FnMut(infernix_runtime::types::GenerationTokenEvent) + Send>> =
            if has_tools {
                None
            } else {
                let (tx_tok, ctx_tok, mid_tok, cid_tok) = (
                    tx.clone(),
                    Arc::clone(&ctx_stream),
                    mid.clone(),
                    cid.clone(),
                );
                Some(Box::new(move |ev| {
                    send_chat_chunk(
                        &tx_tok,
                        &cid_tok,
                        created,
                        &mid_tok,
                        json!({"content": ctx_tok.decode_one_token(ev.token_id)}),
                        None,
                        None,
                    );
                }))
            };
        match ctx_stream.engine.submit(req, cb) {
            Ok(h) => match h.wait() {
                Ok(res) => {
                    ctx_stream
                        .metrics
                        .record_done(res.prompt_tokens, res.completion_tokens);
                    let mut eff_reason = res.finish_reason;
                    if has_tools {
                        let text = ctx_stream.decode_tokens(&res.tokens);
                        let parsed = parse_tool_calls(&text, true, &tool_names, "call");
                        if let Some(det) =
                            guard.check_with_generated(&body, "messages", &parsed.tool_calls)
                        {
                            send_chat_chunk(
                                &tx,
                                &cid,
                                created,
                                &mid,
                                json!({"content": det.message}),
                                None,
                                None,
                            );
                            eff_reason = FinishReason::Stop;
                        } else {
                            if !parsed.text.is_empty() {
                                send_chat_chunk(
                                    &tx,
                                    &cid,
                                    created,
                                    &mid,
                                    json!({"content": parsed.text}),
                                    None,
                                    None,
                                );
                            }
                            if !parsed.tool_calls.is_empty()
                                && res.finish_reason != FinishReason::Cancelled
                            {
                                emit_chat_sse_tool_calls(
                                    &tx,
                                    &cid,
                                    created,
                                    &mid,
                                    &parsed.tool_calls,
                                );
                                if res.finish_reason != FinishReason::Length {
                                    eff_reason = FinishReason::ToolCalls;
                                }
                            }
                        }
                    }
                    let usage = json!({"prompt_tokens": res.prompt_tokens, "completion_tokens": res.completion_tokens, "total_tokens": res.prompt_tokens + res.completion_tokens});
                    send_chat_chunk(
                        &tx,
                        &cid,
                        created,
                        &mid,
                        json!({}),
                        Some(finish_reason_openai(eff_reason)),
                        Some(usage),
                    );
                }
                Err(e) => {
                    ctx_stream.metrics.record_failed(false);
                    let _ = tx.send(Ok(Event::default().data(
                        json!({"error": {"message": e.to_string(), "type": "server_error"}})
                            .to_string(),
                    )));
                }
            },
            Err(e) => {
                ctx_stream.metrics.record_rejected();
                let _ = tx.send(Ok(Event::default().data(
                    json!({"error": {"message": e.to_string(), "type": "invalid_request_error"}})
                        .to_string(),
                )));
            }
        }
        let _ = tx.send(Ok(Event::default().data("[DONE]")));
    });

    Ok(Sse::new(UnboundedReceiverStream::new(rx))
        .keep_alive(KeepAlive::default())
        .into_response())
}

fn chat_sync_json(
    cmpl_id: &str,
    created: u64,
    model: &str,
    message: Value,
    reason: FinishReason,
    (p, c, cached): (u32, u32, u32),
) -> Response {
    Json(json!({
        "id": cmpl_id, "object": "chat.completion", "created": created, "model": model,
        "choices": [{ "index": 0, "message": message, "finish_reason": finish_reason_openai(reason) }],
        "usage": { "prompt_tokens": p, "completion_tokens": c, "total_tokens": p + c, "prompt_tokens_details": { "cached_tokens": cached } }
    })).into_response()
}

fn send_chat_chunk(
    tx: &tokio::sync::mpsc::UnboundedSender<Result<Event, Infallible>>,
    cid: &str,
    created: u64,
    mid: &str,
    delta: Value,
    finish_reason: Option<&str>,
    usage: Option<Value>,
) {
    let mut payload = json!({"id": cid, "object": "chat.completion.chunk", "created": created, "model": mid, "choices": [{ "index": 0, "delta": delta, "finish_reason": finish_reason }]});
    if let Some(u) = usage {
        payload["usage"] = u;
    }
    let _ = tx.send(Ok(Event::default().data(payload.to_string())));
}

pub fn emit_chat_sse_tool_calls(
    tx: &tokio::sync::mpsc::UnboundedSender<Result<Event, Infallible>>,
    cid: &str,
    created: u64,
    mid: &str,
    calls: &[ParsedToolCall],
) {
    for (i, c) in calls.iter().enumerate() {
        send_chat_chunk(
            tx,
            cid,
            created,
            mid,
            json!({"tool_calls": [{"index": i, "id": c.id, "type": "function", "function": {"name": c.name, "arguments": ""}}]}),
            None,
            None,
        );
        send_chat_chunk(
            tx,
            cid,
            created,
            mid,
            json!({"tool_calls": [{"index": i, "function": {"arguments": c.arguments_json}}]}),
            None,
            None,
        );
    }
}

fn chat_loop_break_response(
    cmpl_id: &str,
    created: u64,
    model: &str,
    message: &str,
    stream: bool,
) -> Response {
    if !stream {
        return chat_sync_json(
            cmpl_id,
            created,
            model,
            json!({ "role": "assistant", "content": message }),
            FinishReason::Stop,
            (0, 0, 0),
        );
    }
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<Result<Event, Infallible>>();
    send_chat_chunk(
        &tx,
        cmpl_id,
        created,
        model,
        json!({"role": "assistant"}),
        None,
        None,
    );
    send_chat_chunk(
        &tx,
        cmpl_id,
        created,
        model,
        json!({"content": message}),
        None,
        None,
    );
    send_chat_chunk(&tx, cmpl_id, created, model, json!({}), Some("stop"), None);
    let _ = tx.send(Ok(Event::default().data("[DONE]")));
    Sse::new(UnboundedReceiverStream::new(rx))
        .keep_alive(KeepAlive::default())
        .into_response()
}
