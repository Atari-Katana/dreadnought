use crate::engine_bridge::{format_finish_reason, ServerHandle};
use crate::protocol::{
    ChatCompletionRequest, ChatMessageOut, OpenAiChatResponse, OpenAiFullChoice, OpenAiUsage,
    SglangGenerateChunk, SglangGenerateRequest,
};
use axum::{
    extract::State,
    http::StatusCode,
    response::{
        sse::{Event, KeepAlive, Sse},
        IntoResponse, Response,
    },
    routing::{get, post},
    Json, Router,
};
use dreadnought_core::IncrementalUtf8Decoder;
use dreadnought_sched::SamplingParams;
use serde::Serialize;
use smallvec::SmallVec;
use std::convert::Infallible;
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;

#[derive(Serialize)]
struct OpenAiChatChunkRef<'a> {
    id: &'a str,
    object: &'static str,
    created: u64,
    model: &'a str,
    choices: [OpenAiStreamChoiceRef<'a>; 1],
}

#[derive(Serialize)]
struct OpenAiStreamChoiceRef<'a> {
    index: usize,
    delta: OpenAiDeltaRef<'a>,
    finish_reason: Option<&'static str>,
}

#[derive(Serialize)]
struct OpenAiDeltaRef<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    role: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    content: Option<&'a str>,
}

#[derive(Serialize)]
struct SglangGenerateChunkRef<'a> {
    seq_id: u64,
    token_ids: &'a [u32],
    text: &'a str,
    finish_reason: Option<&'static str>,
}

pub fn build_http_router(handle: ServerHandle) -> Router {
    Router::new()
        .route("/health", get(health_handler))
        .route("/v1/dreadnought/telemetry", get(telemetry_handler))
        .route("/v1/chat/completions", post(openai_chat_handler))
        .route("/generate", post(sglang_generate_handler))
        .with_state(handle)
}

async fn health_handler(State(handle): State<ServerHandle>) -> impl IntoResponse {
    Json(serde_json::json!({
        "status": "ok",
        "engine": "dreadnought-1.0",
        "target_model": handle.model_identity.target_model,
        "draft_model": handle.model_identity.draft_model,
        "speculation_status": handle.model_identity.speculation_status,
        "speculation_reason": handle.model_identity.speculation_reason,
    }))
}

async fn telemetry_handler(State(handle): State<ServerHandle>) -> impl IntoResponse {
    Json(handle.telemetry_snapshot())
}

async fn openai_chat_handler(
    State(handle): State<ServerHandle>,
    Json(req): Json<ChatCompletionRequest>,
) -> Response {
    let prompt_cap: usize = req
        .messages
        .iter()
        .map(|m| m.role.len() + m.content.len() + 28)
        .sum::<usize>()
        + 48;
    let mut formatted_prompt = String::with_capacity(prompt_cap);
    for msg in &req.messages {
        formatted_prompt.push_str("<|im_start|>");
        formatted_prompt.push_str(&msg.role);
        formatted_prompt.push('\n');
        formatted_prompt.push_str(&msg.content);
        formatted_prompt.push_str("<|im_end|>\n");
    }
    formatted_prompt.push_str("<|im_start|>assistant\n<think>\n\n</think>\n\n");

    let prompt_tokens = handle.tokenizer.encode(&formatted_prompt);
    let prompt_len = prompt_tokens.len();
    let mut stop_ids = SmallVec::<[u32; 4]>::from_slice(&req.stop_token_ids);
    if stop_ids.is_empty() && handle.tokenizer.vocab_size() >= 248_047 {
        stop_ids.push(248_046); // <|im_end|>
        stop_ids.push(248_044); // <|endoftext|>
    }
    let sampling = SamplingParams {
        max_new_tokens: req.max_tokens.max(1),
        temperature: req.temperature.max(0.0),
        stop_token_ids: stop_ids,
    };

    let (seq_id, mut delta_rx) =
        match handle.submit_streaming(prompt_tokens, sampling, req.json_schema.as_ref()) {
            Ok(pair) => pair,
            Err(err) => {
                let status = if err.contains("shutting down") {
                    StatusCode::SERVICE_UNAVAILABLE
                } else {
                    StatusCode::BAD_REQUEST
                };
                return (status, err).into_response();
            }
        };

    let created = unix_now();
    let req_id = format!("chatcmpl-dn-{seq_id}");
    let model = req.model;
    let tokenizer = handle.tokenizer.clone();

    if req.stream {
        let (sse_tx, sse_rx) = mpsc::channel::<Result<Event, Infallible>>(64);
        tokio::spawn(async move {
            // Initial role chunk per OpenAI SSE spec
            let role_chunk = OpenAiChatChunkRef {
                id: &req_id,
                object: "chat.completion.chunk",
                created,
                model: &model,
                choices: [OpenAiStreamChoiceRef {
                    index: 0,
                    delta: OpenAiDeltaRef {
                        role: Some("assistant"),
                        content: None,
                    },
                    finish_reason: None,
                }],
            };
            if let Ok(json) = serde_json::to_string(&role_chunk) {
                if sse_tx.send(Ok(Event::default().data(json))).await.is_err() {
                    return;
                }
            }

            let mut utf8_stream = IncrementalUtf8Decoder::new(tokenizer);
            let mut piece = String::with_capacity(64);
            while let Some(delta) = delta_rx.recv().await {
                piece.clear();
                utf8_stream.push_tokens_into(&delta.new_tokens, &mut piece);
                let finish_reason = delta.finish_reason.map(format_finish_reason);
                let is_done = finish_reason.is_some();
                if is_done {
                    utf8_stream.finish_into(&mut piece);
                }
                let text_piece = if piece.is_empty() {
                    None
                } else {
                    Some(piece.as_str())
                };

                // Skip emitting empty mid-stream SSE frames when a token was only a leading UTF-8 byte
                if text_piece.is_none() && !is_done {
                    continue;
                }

                let chunk = OpenAiChatChunkRef {
                    id: &req_id,
                    object: "chat.completion.chunk",
                    created,
                    model: &model,
                    choices: [OpenAiStreamChoiceRef {
                        index: 0,
                        delta: OpenAiDeltaRef {
                            role: None,
                            content: text_piece,
                        },
                        finish_reason,
                    }],
                };
                if let Ok(json) = serde_json::to_string(&chunk) {
                    if sse_tx.send(Ok(Event::default().data(json))).await.is_err() {
                        return;
                    }
                }
                if is_done {
                    break;
                }
            }
            let _ = sse_tx.send(Ok(Event::default().data("[DONE]"))).await;
        });

        Sse::new(ReceiverStream::new(sse_rx))
            .keep_alive(KeepAlive::default())
            .into_response()
    } else {
        let mut all_tokens = Vec::new();
        let mut finish_str = "stop".to_string();
        while let Some(delta) = delta_rx.recv().await {
            all_tokens.extend_from_slice(&delta.new_tokens);
            if let Some(reason) = delta.finish_reason {
                finish_str = format_finish_reason(reason).to_string();
                break;
            }
        }
        let content = tokenizer.decode(&all_tokens);
        let completion_tokens = all_tokens.len();
        Json(OpenAiChatResponse {
            id: req_id,
            object: "chat.completion",
            created,
            model,
            choices: vec![OpenAiFullChoice {
                index: 0,
                message: ChatMessageOut {
                    role: "assistant",
                    content,
                },
                finish_reason: finish_str,
            }],
            usage: OpenAiUsage {
                prompt_tokens: prompt_len,
                completion_tokens,
                total_tokens: prompt_len + completion_tokens,
            },
        })
        .into_response()
    }
}

/// SGLang `/generate` native endpoint accepting either raw `input_ids` or `text`.
async fn sglang_generate_handler(
    State(handle): State<ServerHandle>,
    Json(req): Json<SglangGenerateRequest>,
) -> Response {
    let prompt_tokens = match (req.input_ids, req.text) {
        (Some(ids), _) if !ids.is_empty() => ids,
        (_, Some(ref txt)) => handle.tokenizer.encode(txt),
        _ => return (StatusCode::BAD_REQUEST, "Provide `input_ids` or `text`").into_response(),
    };
    let sampling = SamplingParams {
        max_new_tokens: req.max_new_tokens.max(1),
        temperature: req.temperature.max(0.0),
        stop_token_ids: SmallVec::from_slice(&req.stop_token_ids),
    };

    let (seq_id, mut delta_rx) =
        match handle.submit_streaming(prompt_tokens, sampling, req.json_schema.as_ref()) {
            Ok(pair) => pair,
            Err(err) => {
                let status = if err.contains("shutting down") {
                    StatusCode::SERVICE_UNAVAILABLE
                } else {
                    StatusCode::BAD_REQUEST
                };
                return (status, err).into_response();
            }
        };

    let tokenizer = handle.tokenizer.clone();
    if req.stream {
        let (sse_tx, sse_rx) = mpsc::channel::<Result<Event, Infallible>>(64);
        tokio::spawn(async move {
            let mut utf8_stream = IncrementalUtf8Decoder::new(tokenizer);
            let mut piece = String::with_capacity(64);
            while let Some(delta) = delta_rx.recv().await {
                let finish_reason = delta.finish_reason.map(format_finish_reason);
                let is_done = finish_reason.is_some();
                piece.clear();
                utf8_stream.push_tokens_into(&delta.new_tokens, &mut piece);
                if is_done {
                    utf8_stream.finish_into(&mut piece);
                }
                let chunk = SglangGenerateChunkRef {
                    seq_id,
                    token_ids: &delta.new_tokens,
                    text: &piece,
                    finish_reason,
                };
                if let Ok(json) = serde_json::to_string(&chunk) {
                    if sse_tx.send(Ok(Event::default().data(json))).await.is_err() {
                        return;
                    }
                }
                if is_done {
                    break;
                }
            }
        });
        Sse::new(ReceiverStream::new(sse_rx))
            .keep_alive(KeepAlive::default())
            .into_response()
    } else {
        let mut out_ids = Vec::new();
        let mut finish_str = None;
        while let Some(delta) = delta_rx.recv().await {
            out_ids.extend_from_slice(&delta.new_tokens);
            if let Some(reason) = delta.finish_reason {
                finish_str = Some(format_finish_reason(reason).to_string());
                break;
            }
        }
        Json(SglangGenerateChunk {
            seq_id,
            text: tokenizer.decode(&out_ids),
            token_ids: out_ids,
            finish_reason: finish_str,
        })
        .into_response()
    }
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}
