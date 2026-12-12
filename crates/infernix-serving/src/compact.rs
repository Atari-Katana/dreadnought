//! Real GPU-backed `/v1/responses/compact` context compaction endpoint.

use std::sync::Arc;

use axum::Json;
use infernix_runtime::types::GenerationRequest;
use serde_json::{Value, json};

use crate::error::{ApiError, next_id};
use crate::metrics::unix_time_secs;
use crate::openai_chat::{build_sampling_from_body, build_stop_policy};
use crate::openai_responses::{encode_responses_prompt, extract_responses_input};
use crate::prompt_bridge::{ServingContext, extract_text};

fn is_system_item(item: &Value) -> bool {
    matches!(
        item.get("role").and_then(Value::as_str),
        Some("system" | "developer")
    )
}

/// Partitions input items into preserved system items, older items to summarize, and recent kept items.
pub fn partition_compact_items(
    input_items: Vec<Value>,
    keep_recent: usize,
) -> (Vec<Value>, Vec<Value>, Vec<Value>) {
    let mut preserved_system = Vec::new();
    let mut conversational = Vec::new();
    for item in input_items {
        if is_system_item(&item) {
            preserved_system.push(item);
        } else {
            conversational.push(item);
        }
    }
    let keep_n = keep_recent.min(conversational.len());
    let split_idx = conversational.len().saturating_sub(keep_n);
    let recent = conversational.split_off(split_idx);
    (preserved_system, conversational, recent)
}

/// Computes available summary token budget after reserving context margin.
pub fn compute_compact_max_tokens(
    max_ctx: usize,
    prompt_tokens_len: usize,
    margin_tokens: usize,
    default_summary_tokens: u32,
) -> Option<u32> {
    let avail = max_ctx.saturating_sub(prompt_tokens_len.saturating_add(margin_tokens));
    if avail == 0 {
        None
    } else {
        Some(default_summary_tokens.min(avail as u32))
    }
}

fn render_item_for_summary(item: &Value) -> String {
    let kind = item.get("type").and_then(Value::as_str).unwrap_or("");
    match kind {
        "function_call" => {
            let name = item.get("name").and_then(Value::as_str).unwrap_or("tool");
            let args = item
                .get("arguments")
                .and_then(Value::as_str)
                .unwrap_or("{}");
            format!("[assistant tool_call {name}({args})]")
        }
        "function_call_output" => {
            let call_id = item.get("call_id").and_then(Value::as_str).unwrap_or("");
            let out = item.get("output").map(extract_text).unwrap_or_default();
            format!("[tool {call_id}]: {out}")
        }
        _ => {
            let role = item.get("role").and_then(Value::as_str).unwrap_or("user");
            let text = item
                .get("content")
                .map(extract_text)
                .unwrap_or_else(|| item.to_string());
            format!("[{role}]: {text}")
        }
    }
}

fn parse_optional_usize(
    body: &Value,
    key: &str,
    positive_only: bool,
) -> Result<Option<usize>, ApiError> {
    match body.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => {
            let n = v
                .as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .filter(|&n| !positive_only || n > 0)
                .ok_or_else(|| {
                    ApiError::invalid_request(format!("'{key}' must be a valid integer"))
                })?;
            Ok(Some(n))
        }
    }
}

/// Executes `/v1/responses/compact`: preserves system instructions and recent turns,
/// summarizes older turns on the GPU `Engine`, and returns compacted items + token usage.
pub async fn compact_responses(
    ctx: Arc<ServingContext>,
    body: Value,
) -> Result<Json<Value>, ApiError> {
    ctx.require_generation()?;

    let mut input_items = extract_responses_input(&body)?;
    if let Some(prev_id) = body.get("previous_response_id").and_then(Value::as_str) {
        let guard = ctx.lock_responses()?;
        let prev = guard.get(prev_id).ok_or_else(|| {
            ApiError::not_found(format!("previous_response_id '{prev_id}' not found"))
        })?;
        let mut combined = prev.input_items.clone();
        combined.extend(input_items);
        input_items = combined;
    }
    if input_items.is_empty() {
        return Err(ApiError::invalid_request("'input' must not be empty"));
    }

    let sv = &infernix_core::tuning::active_tuning().serving;
    let keep_recent = parse_optional_usize(&body, "keep_recent", false)?
        .unwrap_or(sv.compact_default_keep_recent);
    let target_tokens = parse_optional_usize(&body, "target_tokens", true)?;
    let explicit_max_output = match body.get("max_output_tokens") {
        None | Some(Value::Null) => None,
        Some(v) => Some(
            v.as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .filter(|&n| n > 0)
                .ok_or_else(|| {
                    ApiError::invalid_request("'max_output_tokens' must be a positive u32")
                })?,
        ),
    };

    let orig_tokens = encode_responses_prompt(&ctx, &body, &input_items, body.get("tools"), false)?;
    let orig_token_count = u32::try_from(orig_tokens.len()).unwrap_or(u32::MAX);

    let (preserved_system, older, recent) = partition_compact_items(input_items, keep_recent);
    let within_budget = target_tokens.is_some_and(|t| orig_tokens.len() <= t);

    if older.is_empty() || within_budget {
        let mut output = preserved_system;
        output.extend(older);
        output.extend(recent);
        return Ok(Json(json!({
            "id": next_id("cmp"),
            "object": "response.compaction",
            "created_at": unix_time_secs(),
            "model": ctx.model_id,
            "output": output,
            "usage": {
                "input_tokens": orig_token_count,
                "output_tokens": 0,
                "total_tokens": orig_token_count,
            }
        })));
    }

    let transcript = older
        .iter()
        .map(render_item_for_summary)
        .collect::<Vec<_>>()
        .join("\n");
    let summary_msgs = json!([
        {
            "role": "system",
            "content": "Summarize prior conversation turns concisely, preserving key facts, decisions, constraints, and user goals."
        },
        {
            "role": "user",
            "content": format!("Conversation turns to compact:\n{transcript}")
        }
    ]);
    let (prompt_tokens, _) = ctx.encode_messages(&summary_msgs, true)?;

    let max_ctx = if ctx.options.max_context_auto {
        ctx.engine.metadata().max_position_embeddings as usize
    } else {
        ctx.options.max_context as usize
    };
    let max_tokens = match explicit_max_output {
        Some(m) => m,
        None => compute_compact_max_tokens(
            max_ctx,
            prompt_tokens.len(),
            sv.compact_context_margin_tokens,
            sv.compact_default_summary_tokens,
        )
        .ok_or_else(|| {
            ApiError::invalid_request(
                "compaction summarization prompt exceeds configured max_context",
            )
        })?,
    };

    let req = GenerationRequest {
        prompt_tokens,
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

    let summary_text = ctx.decode_tokens(&res.tokens);
    let summary_item = json!({
        "id": next_id("msg"),
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "compacted": true,
        "compacted_items": older.len(),
        "content": [{
            "type": "output_text",
            "text": summary_text,
            "annotations": []
        }]
    });

    let mut output = preserved_system;
    output.push(summary_item);
    output.extend(recent);

    Ok(Json(json!({
        "id": next_id("cmp"),
        "object": "response.compaction",
        "created_at": unix_time_secs(),
        "model": ctx.model_id,
        "output": output,
        "usage": {
            "input_tokens": res.prompt_tokens,
            "output_tokens": res.completion_tokens,
            "total_tokens": res.prompt_tokens + res.completion_tokens,
        }
    })))
}
