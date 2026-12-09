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
        "json_schema" => {
            let schema = rf
                .get("json_schema")
                .and_then(|j| j.get("schema"))
                .ok_or_else(|| ApiError::invalid_request("json_schema missing 'schema'"))?;
            Ok(Some(OutputConstraint::JsonSchema(schema.to_string())))
        }
        "regex" => {
            let pat = rf
                .get("regex")
                .and_then(Value::as_str)
                .ok_or_else(|| ApiError::invalid_request("regex format missing 'regex'"))?;
            Ok(Some(OutputConstraint::Regex(pat.to_owned())))
        }
        "choice" => {
            let arr = rf
                .get("choice")
                .and_then(Value::as_array)
                .ok_or_else(|| ApiError::invalid_request("choice format missing 'choice' array"))?;
            let opts: Vec<String> = arr
                .iter()
                .filter_map(Value::as_str)
                .map(str::to_owned)
                .collect();
            Ok(Some(OutputConstraint::Choice(opts)))
        }
        "grammar" | "gbnf" => {
            let g = rf
                .get("grammar")
                .and_then(Value::as_str)
                .ok_or_else(|| ApiError::invalid_request("grammar format missing 'grammar'"))?;
            Ok(Some(OutputConstraint::Gbnf(g.to_owned())))
        }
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
    let ov = SamplingOverrides {
        temperature: body
            .get("temperature")
            .and_then(Value::as_f64)
            .map(|v| v as f32),
        top_k: body.get("top_k").and_then(Value::as_i64).map(|v| v as i32),
        top_p: body.get("top_p").and_then(Value::as_f64).map(|v| v as f32),
        min_p: body.get("min_p").and_then(Value::as_f64).map(|v| v as f32),
        presence_penalty: body
            .get("presence_penalty")
            .and_then(Value::as_f64)
            .map(|v| v as f32),
        frequency_penalty: body
            .get("frequency_penalty")
            .and_then(Value::as_f64)
            .map(|v| v as f32),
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
    let mut eos = Vec::new();
    if let Some(eid) = ctx.engine.metadata().eos_token_id {
        eos.push(eid);
    }
    let mut stop_sequences = Vec::new();
    if let Some(sv) = body.get("stop") {
        if let Some(s) = sv.as_str()
            && !s.is_empty()
            && let Ok(ids) = ctx.encode_prompt_text(s)
        {
            stop_sequences.push(ids);
        } else if let Some(arr) = sv.as_array() {
            for item in arr {
                if let Some(s) = item.as_str()
                    && !s.is_empty()
                    && let Ok(ids) = ctx.encode_prompt_text(s)
                {
                    stop_sequences.push(ids);
                }
            }
        }
    }
    StopPolicy {
        eos_tokens: eos,
        stop_sequences,
        ignore_eos: body
            .get("ignore_eos")
            .and_then(Value::as_bool)
            .unwrap_or(false),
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
    let (prompt_tokens, _) = ctx.encode_messages(msgs, true)?;
    let constraint = parse_response_format(&body)?;
    let compiled_grammar = constraint
        .as_ref()
        .map(|c| ctx.compile_constraint(c))
        .transpose()?;
    let max_tokens = body
        .get("max_completion_tokens")
        .or_else(|| body.get("max_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or(128) as u32;
    let stream_flag = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let sampling = build_sampling_from_body(&body, &ctx.options, compiled_grammar.is_some())?;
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
        compiled_grammar,
        ..GenerationRequest::greedy(Vec::new(), 0)
    };

    let cmpl_id = next_id("chatcmpl");
    let created = unix_time_secs();
    let model = ctx.model_id.clone();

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
        let body = json!({
            "id": cmpl_id,
            "object": "chat.completion",
            "created": created,
            "model": model,
            "choices": [{
                "index": 0,
                "message": { "role": "assistant", "content": text },
                "finish_reason": finish_reason_openai(res.finish_reason),
            }],
            "usage": {
                "prompt_tokens": res.prompt_tokens,
                "completion_tokens": res.completion_tokens,
                "total_tokens": res.prompt_tokens + res.completion_tokens,
                "prompt_tokens_details": { "cached_tokens": res.cached_prefix_tokens },
            }
        });
        return Ok(Json(body).into_response());
    }

    let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<Result<Event, Infallible>>();
    let ctx_stream = Arc::clone(&ctx);
    let mid = model.clone();
    let cid = cmpl_id.clone();
    tokio::task::spawn_blocking(move || {
        let _ = tx.send(Ok(Event::default().data(
            json!({
                "id": cid,
                "object": "chat.completion.chunk",
                "created": created,
                "model": mid,
                "choices": [{ "index": 0, "delta": { "role": "assistant" }, "finish_reason": null }]
            })
            .to_string(),
        )));

        let tx_tok = tx.clone();
        let ctx_tok = Arc::clone(&ctx_stream);
        let mid_tok = mid.clone();
        let cid_tok = cid.clone();
        let cb: Box<dyn FnMut(infernix_runtime::types::GenerationTokenEvent) + Send> = Box::new(
            move |ev| {
                let piece = ctx_tok.decode_one_token(ev.token_id);
                let _ = tx_tok.send(Ok(Event::default().data(
                    json!({
                        "id": cid_tok,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": mid_tok,
                        "choices": [{ "index": 0, "delta": { "content": piece }, "finish_reason": null }]
                    })
                    .to_string(),
                )));
            },
        );

        match ctx_stream.engine.submit(req, Some(cb)) {
            Ok(h) => match h.wait() {
                Ok(res) => {
                    ctx_stream
                        .metrics
                        .record_done(res.prompt_tokens, res.completion_tokens);
                    let _ = tx.send(Ok(Event::default().data(
                        json!({
                            "id": cid,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": mid,
                            "choices": [{
                                "index": 0,
                                "delta": {},
                                "finish_reason": finish_reason_openai(res.finish_reason),
                            }],
                            "usage": {
                                "prompt_tokens": res.prompt_tokens,
                                "completion_tokens": res.completion_tokens,
                                "total_tokens": res.prompt_tokens + res.completion_tokens,
                            }
                        })
                        .to_string(),
                    )));
                }
                Err(_) => ctx_stream.metrics.record_failed(false),
            },
            Err(_) => ctx_stream.metrics.record_rejected(),
        }
        let _ = tx.send(Ok(Event::default().data("[DONE]")));
    });

    Ok(Sse::new(UnboundedReceiverStream::new(rx))
        .keep_alive(KeepAlive::default())
        .into_response())
}
