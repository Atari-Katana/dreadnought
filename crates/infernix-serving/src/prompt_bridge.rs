//! ServingContext bridging HTTP routes to `Engine`, `Tokenizer`, `JinjaTemplate`, `GrammarCache`,
//! `ResponsesStore`, and `ServerMetrics`.

use std::sync::{Arc, Mutex};

use infernix_artifact::reader::ArtifactReader;
use infernix_product::serve_options::ServeOptions;
use infernix_runtime::engine::Engine;
use infernix_text::grammar::{CompiledGrammar, GrammarCache, OutputConstraint};
use infernix_text::jinja::{ChatMessage, JinjaTemplate, lower_messages_roles};
use infernix_text::tokenizer::{DecodeOptions, EncodeOptions, Tokenizer, qwen_tokenizer_pipeline};
use serde_json::Value;

use crate::error::ApiError;
use crate::metrics::ServerMetrics;
use crate::responses_store::ResponsesStore;

pub struct ServingContext {
    pub engine: Arc<Engine>,
    pub options: ServeOptions,
    pub model_id: String,
    pub tokenizer: Option<Arc<Tokenizer>>,
    pub template: Option<JinjaTemplate>,
    pub grammars: GrammarCache,
    pub metrics: ServerMetrics,
    pub responses: Mutex<ResponsesStore>,
}

impl ServingContext {
    pub fn new(engine: Arc<Engine>, options: ServeOptions) -> Self {
        let model_id = options.public_model_id();
        let (tokenizer, template) = load_text_resources(&options.artifact_path);
        let store = ResponsesStore::new(
            options.response_store_max_records,
            options.response_store_max_bytes,
        );
        Self {
            engine,
            options,
            model_id,
            tokenizer,
            template,
            grammars: GrammarCache::new(),
            metrics: ServerMetrics::new(),
            responses: Mutex::new(store),
        }
    }

    pub fn require_generation(&self) -> Result<(), ApiError> {
        if self.options.causal_scoring {
            return Err(ApiError::not_supported(
                "generation_not_enabled",
                "this server only scores (--causal-scoring) and generates nothing: use POST /v1/score",
            ));
        }
        if !self.engine.is_available() {
            return Err(ApiError::service_unavailable("engine is not available"));
        }
        Ok(())
    }

    pub fn encode_prompt_text(&self, text: &str) -> Result<Vec<i32>, ApiError> {
        let vocab = self.engine.metadata().vocab_size.max(32);
        if let Some(tok) = &self.tokenizer {
            let mut ids = tok
                .encode(text, &EncodeOptions::default())
                .map_err(|e| ApiError::invalid_request(format!("tokenization failed: {e}")))?;
            if ids.is_empty() {
                ids.push(0);
            }
            return Ok(ids);
        }
        // Fallback byte->vocab mapping only when an artifact has no bundled tokenizer resource.
        let mut ids: Vec<i32> = text
            .bytes()
            .map(|b| i32::from(b) % (vocab as i32))
            .collect();
        if ids.is_empty() {
            ids.push(0);
        }
        Ok(ids)
    }

    pub fn encode_messages(
        &self,
        messages_val: &Value,
        add_generation_prompt: bool,
    ) -> Result<(Vec<i32>, String), ApiError> {
        let arr = messages_val
            .as_array()
            .ok_or_else(|| ApiError::invalid_request("'messages' must be an array"))?;
        if arr.is_empty() {
            return Err(ApiError::invalid_request("'messages' must not be empty"));
        }
        let mut msgs: Vec<ChatMessage> = Vec::with_capacity(arr.len());
        for item in arr {
            let m: ChatMessage = serde_json::from_value(item.clone())
                .map_err(|e| ApiError::invalid_request(format!("invalid message object: {e}")))?;
            msgs.push(m);
        }
        lower_messages_roles(&mut msgs, true);

        let rendered = if let Some(tmpl) = &self.template {
            let ctx_val = serde_json::json!({
                "messages": msgs,
                "tools": Value::Null,
                "add_generation_prompt": add_generation_prompt,
                "enable_thinking": false,
            });
            tmpl.render(&ctx_val)
                .map_err(|e| ApiError::invalid_request(format!("chat template error: {e}")))?
                .text
        } else {
            let mut buf = String::new();
            for m in &msgs {
                let text = extract_text(&m.content);
                buf.push_str("<|im_start|>");
                buf.push_str(&m.role);
                buf.push('\n');
                buf.push_str(&text);
                buf.push_str("<|im_end|>\n");
            }
            if add_generation_prompt {
                buf.push_str("<|im_start|>assistant\n");
            }
            buf
        };
        let ids = self.encode_prompt_text(&rendered)?;
        Ok((ids, rendered))
    }

    pub fn decode_tokens(&self, tokens: &[i32]) -> String {
        if let Some(tok) = &self.tokenizer {
            let opts = DecodeOptions {
                skip_special_tokens: true,
                stop_token_ids: Vec::new(),
            };
            if let Ok(s) = tok.decode(tokens, &opts) {
                return s;
            }
        }
        let bytes: Vec<u8> = tokens
            .iter()
            .map(|&t| (t.rem_euclid(95) + 32) as u8)
            .collect();
        String::from_utf8_lossy(&bytes).into_owned()
    }

    pub fn decode_one_token(&self, token_id: i32) -> String {
        self.decode_tokens(&[token_id])
    }

    pub fn compile_constraint(
        &self,
        constraint: &OutputConstraint,
    ) -> Result<Arc<CompiledGrammar>, ApiError> {
        self.grammars
            .get_or_compile(constraint)
            .map_err(|e| ApiError::invalid_request(format!("invalid output constraint: {e}")))
    }
}

pub fn extract_text(content: &Value) -> String {
    match content {
        Value::String(s) => s.clone(),
        Value::Array(parts) => parts
            .iter()
            .filter_map(|p| {
                p.get("text")
                    .and_then(Value::as_str)
                    .or_else(|| p.get("content").and_then(Value::as_str))
            })
            .collect::<Vec<_>>()
            .join("\n"),
        Value::Null => String::new(),
        other => other.to_string(),
    }
}

fn load_text_resources(path: &std::path::Path) -> (Option<Arc<Tokenizer>>, Option<JinjaTemplate>) {
    let Ok(reader) = ArtifactReader::open(path) else {
        return (None, None);
    };
    let dir = reader.directory();
    let tok = dir
        .objects
        .iter()
        .enumerate()
        .find(|(_, o)| o.id().contains("tokenizer") && !o.id().contains("config"))
        .and_then(|(idx, _)| {
            reader
                .read_object(infernix_artifact::schema::ObjectHandle(idx))
                .ok()
        })
        .and_then(|bytes| String::from_utf8(bytes).ok())
        .and_then(|json| {
            let pipe = qwen_tokenizer_pipeline(&json).ok()?;
            Tokenizer::from_json(&json, pipe).ok().map(Arc::new)
        });
    let tmpl = dir
        .components
        .get("text")
        .and_then(|c| c.config.get("chat_template"))
        .and_then(Value::as_str)
        .and_then(|src| JinjaTemplate::new(src.to_owned(), "chat_template".to_owned()).ok());
    (tok, tmpl)
}
