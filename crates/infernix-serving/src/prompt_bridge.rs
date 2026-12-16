//! ServingContext bridging HTTP routes to `Engine`, `Tokenizer`, `JinjaTemplate`, `GrammarCache`,
//! `ResponsesStore`, and `ServerMetrics`.

use std::collections::{BTreeMap, HashSet};
use std::sync::{Arc, Mutex, MutexGuard};

use infernix_artifact::reader::ArtifactReader;
use infernix_product::serve_options::ServeOptions;
use infernix_runtime::engine::Engine;
use infernix_text::grammar::{CompiledGrammar, GrammarCache, OutputConstraint};
use infernix_text::jinja::{ChatMessage, JinjaTemplate, lower_messages_roles};
use infernix_text::tokenizer::{DecodeOptions, EncodeOptions, Tokenizer, qwen_tokenizer_pipeline};
use serde_json::{Map, Value, json};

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
        self.encode_messages_with_tools(messages_val, None, add_generation_prompt)
    }

    pub fn encode_messages_with_tools(
        &self,
        messages_val: &Value,
        tools: Option<&Value>,
        add_generation_prompt: bool,
    ) -> Result<(Vec<i32>, String), ApiError> {
        let arr = messages_val
            .as_array()
            .ok_or_else(|| ApiError::invalid_request("'messages' must be an array"))?;
        if arr.is_empty() {
            return Err(ApiError::invalid_request("'messages' must not be empty"));
        }
        let mut msgs: Vec<ChatMessage> = normalize_messages_for_template(arr);
        if msgs.is_empty() {
            for item in arr {
                let m: ChatMessage = serde_json::from_value(item.clone()).map_err(|e| {
                    ApiError::invalid_request(format!("invalid message object: {e}"))
                })?;
                msgs.push(m);
            }
        }
        lower_messages_roles(&mut msgs, true);
        let tools_val = normalize_tools_for_template(tools);

        let rendered = if let Some(tmpl) = &self.template {
            let ctx_val = serde_json::json!({
                "messages": msgs,
                "tools": tools_val,
                "add_generation_prompt": add_generation_prompt,
                "enable_thinking": false,
            });
            tmpl.render(&ctx_val)
                .map_err(|e| ApiError::invalid_request(format!("chat template error: {e}")))?
                .text
        } else {
            let mut buf = String::new();
            if let Some(tool_arr) = tools_val.as_array()
                && !tool_arr.is_empty()
            {
                buf.push_str("<|im_start|>system\n<tools>\n");
                for t in tool_arr {
                    buf.push_str(&t.to_string());
                    buf.push('\n');
                }
                buf.push_str("</tools><|im_end|>\n");
            }
            for m in &msgs {
                let text = extract_text(&m.content);
                buf.push_str("<|im_start|>");
                buf.push_str(&m.role);
                buf.push('\n');
                buf.push_str(&text);
                if let Some(calls) = m.tool_calls.as_ref().and_then(Value::as_array) {
                    for call in calls {
                        buf.push_str("\n<tool_call>");
                        buf.push_str(&call.to_string());
                        buf.push_str("</tool_call>");
                    }
                }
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

    /// Creates an incremental UTF-8 stream decoder for SSE token emission.
    pub fn new_stream_decoder(&self) -> crate::stream_decode::StreamTokenDecoder {
        crate::stream_decode::StreamTokenDecoder::new(self.tokenizer.clone())
    }

    pub fn compile_constraint(
        &self,
        constraint: &OutputConstraint,
    ) -> Result<Arc<CompiledGrammar>, ApiError> {
        self.grammars
            .get_or_compile(constraint)
            .map_err(|e| ApiError::invalid_request(format!("invalid output constraint: {e}")))
    }

    pub fn lock_responses(&self) -> Result<MutexGuard<'_, ResponsesStore>, ApiError> {
        self.responses
            .lock()
            .map_err(|_| ApiError::internal("response store lock poisoned"))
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
                    .map(str::to_owned)
                    .or_else(|| p.get("content").and_then(Value::as_str).map(str::to_owned))
                    .or_else(|| {
                        if p.get("type").and_then(Value::as_str) == Some("document") {
                            p.get("source")
                                .and_then(|s| s.get("data").or_else(|| s.get("text")))
                                .and_then(Value::as_str)
                                .map(str::to_owned)
                        } else {
                            None
                        }
                    })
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
    let tmpl = crate::stream_decode::load_chat_template(&reader);
    (tok, tmpl)
}

const MAX_JSON_DEPTH: usize = 64;

fn canonical_json_depth(v: &Value, depth: usize) -> Value {
    if depth >= MAX_JSON_DEPTH {
        return v.clone();
    }
    match v {
        Value::Object(m) => Value::Object(
            m.iter()
                .map(|(k, x)| (k.clone(), canonical_json_depth(x, depth + 1)))
                .collect::<BTreeMap<_, _>>()
                .into_iter()
                .collect(),
        ),
        Value::Array(a) => Value::Array(
            a.iter()
                .map(|x| canonical_json_depth(x, depth + 1))
                .collect(),
        ),
        other => other.clone(),
    }
}

pub fn canonical_json_value(v: &Value) -> Value {
    canonical_json_depth(v, 0)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SearchToolSpec {
    pub name: String,
    pub is_regex: bool,
}

#[derive(Debug, Clone)]
pub struct DeferredToolPartition {
    pub active_tools: Vec<Value>,
    pub deferred_tools: Vec<Value>,
    pub search_tools: Vec<SearchToolSpec>,
}

fn collect_tool_refs(v: &Value, loaded: &mut HashSet<String>) {
    let items = v
        .get("tool_references")
        .or_else(|| v.is_array().then_some(v))
        .and_then(Value::as_array);
    for r in items.into_iter().flatten() {
        let is_ref = v.is_object() || r["type"].as_str() == Some("tool_reference");
        if is_ref && let Some(n) = r["tool_name"].as_str().filter(|s| !s.is_empty()) {
            loaded.insert(n.to_owned());
        }
    }
}

pub fn partition_deferred_tools(
    tools: Option<&Value>,
    messages: Option<&Value>,
) -> DeferredToolPartition {
    let mut loaded = HashSet::new();
    for m in messages.and_then(Value::as_array).into_iter().flatten() {
        for p in m["content"].as_array().into_iter().flatten() {
            if matches!(
                p["type"].as_str(),
                Some("tool_search_tool_result" | "tool_result")
            ) {
                collect_tool_refs(&p["content"], &mut loaded);
            }
        }
    }
    let (mut active_tools, mut deferred_tools, mut search_tools) =
        (Vec::new(), Vec::new(), Vec::new());
    for t in tools.and_then(Value::as_array).into_iter().flatten() {
        let kind = t["type"].as_str().unwrap_or("");
        let name = t["function"]["name"]
            .as_str()
            .or_else(|| t["name"].as_str())
            .unwrap_or("");
        if kind.starts_with("tool_search_tool") {
            search_tools.push(SearchToolSpec {
                name: t["name"].as_str().unwrap_or(kind).into(),
                is_regex: kind.contains("regex"),
            });
        } else if t["defer_loading"] == Value::Bool(true) && !loaded.contains(name) {
            deferred_tools.push(t.clone());
        } else {
            active_tools.push(t.clone());
        }
    }
    DeferredToolPartition {
        active_tools,
        deferred_tools,
        search_tools,
    }
}

pub fn build_tool_search_result_block(tool_use_id: &str, matches: &[Value]) -> Value {
    let refs: Vec<Value> = matches
        .iter()
        .filter_map(|t| {
            t["function"]["name"]
                .as_str()
                .or_else(|| t["name"].as_str())
        })
        .map(|n| json!({"type": "tool_reference", "tool_name": n}))
        .collect();
    json!({"type": "tool_search_tool_result", "tool_use_id": tool_use_id, "content": {"type": "tool_search_tool_search_result", "tool_references": refs}})
}

pub fn canonical_arguments(raw: &str) -> String {
    serde_json::from_str::<Value>(raw)
        .ok()
        .and_then(|v| serde_json::to_string(&canonical_json_value(&v)).ok())
        .unwrap_or_else(|| raw.trim().into())
}

pub fn extract_tool_names(tools: Option<&Value>) -> Vec<String> {
    tools
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|t| {
            t["function"]["name"]
                .as_str()
                .or_else(|| t["name"].as_str())
                .map(str::to_owned)
        })
        .collect()
}

pub fn normalize_tool_definition(tool: &Value) -> Option<Value> {
    if tool
        .get("type")
        .and_then(Value::as_str)
        .is_some_and(|k| k.starts_with("tool_search_tool"))
    {
        return None;
    }
    let f_in = tool.get("function").unwrap_or(tool);
    let name = f_in.get("name").and_then(Value::as_str)?;
    let params = f_in
        .get("parameters")
        .or_else(|| f_in.get("input_schema"))
        .cloned()
        .unwrap_or_else(|| json!({"type": "object", "properties": {}}));
    let mut f = Map::from_iter([("name".into(), json!(name)), ("parameters".into(), params)]);
    if let Some(d) = f_in.get("description").and_then(Value::as_str) {
        f.insert("description".into(), json!(d));
    }
    if let Some(s) = f_in.get("strict").and_then(Value::as_bool) {
        f.insert("strict".into(), json!(s));
    }
    Some(json!({"type": "function", "function": Value::Object(f)}))
}

pub fn normalize_tools_for_template(tools: Option<&Value>) -> Value {
    let norm: Vec<Value> = tools
        .and_then(Value::as_array)
        .map(|a| a.iter().filter_map(normalize_tool_definition).collect())
        .unwrap_or_default();
    if norm.is_empty() {
        Value::Null
    } else {
        Value::Array(norm)
    }
}

pub fn normalize_messages_for_template(items: &[Value]) -> Vec<ChatMessage> {
    fn s<'a>(v: &'a Value, k: &str) -> &'a str {
        v.get(k).and_then(Value::as_str).unwrap_or("")
    }
    let mk =
        |role: &str, content: Value, tool_calls: Option<Value>, id: Option<String>| ChatMessage {
            role: role.into(),
            content,
            tool_calls,
            tool_call_id: id,
            name: None,
        };
    let mut out = Vec::new();
    for item in items {
        match s(item, "type") {
            "function_call" => {
                let args: Value =
                    serde_json::from_str(s(item, "arguments")).unwrap_or_else(|_| json!({}));
                out.push(mk(
                    "assistant",
                    json!(""),
                    Some(json!([{"name": s(item, "name"), "arguments": args}])),
                    None,
                ));
            }
            "function_call_output" => {
                let c = item.get("output").cloned().unwrap_or_else(|| json!(""));
                out.push(mk("tool", c, None, Some(s(item, "call_id").into())));
            }
            _ => {
                if let Some(parts) = item.get("content").and_then(Value::as_array) {
                    let (mut texts, mut calls) = (Vec::new(), Vec::new());
                    for p in parts {
                        match s(p, "type") {
                            "text" | "input_text" | "output_text" => texts.push(s(p, "text").to_owned()),
                            "document" => texts.push(extract_text(&Value::Array(vec![p.clone()]))),
                            "tool_use" | "server_tool_use" => calls.push(json!({"name": s(p, "name"), "arguments": p.get("input").cloned().unwrap_or_else(|| json!({}))})),
                            "tool_result" => {
                                let c = match p.get("content") {
                                    Some(Value::Array(a)) => json!(a.iter().filter_map(|x| x.get("text").and_then(Value::as_str)).collect::<Vec<_>>().join("\n")),
                                    Some(v) => v.clone(),
                                    None => json!(""),
                                };
                                out.push(mk("tool", c, None, Some(s(p, "tool_use_id").into())));
                            }
                            _ => {}
                        }
                    }
                    if !texts.is_empty() || !calls.is_empty() {
                        let role = item.get("role").and_then(Value::as_str).unwrap_or("user");
                        out.push(mk(
                            role,
                            json!(texts.join("\n")),
                            (!calls.is_empty()).then_some(Value::Array(calls)),
                            None,
                        ));
                    }
                } else if let Ok(m) = serde_json::from_value::<ChatMessage>(item.clone()) {
                    out.push(m);
                }
            }
        }
    }
    out
}
