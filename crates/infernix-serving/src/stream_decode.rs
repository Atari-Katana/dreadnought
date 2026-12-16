//! Artifact chat-template loading and incremental UTF-8 streaming token decoder.

use std::sync::Arc;

use infernix_artifact::reader::ArtifactReader;
use infernix_artifact::schema::ObjectHandle;
use infernix_text::jinja::JinjaTemplate;
use infernix_text::tokenizer::{IncrementalUtf8Decoder, Tokenizer};
use serde_json::Value;

/// Loads the Jinja2 chat template from `.infernix` resources, config, or `tokenizer_config.json`.
pub fn load_chat_template(reader: &ArtifactReader) -> Option<JinjaTemplate> {
    let dir = reader.directory();
    let mut candidates = Vec::new();
    if let Some(comp) = dir.components.get("text") {
        for key in ["chat_template.jinja", "chat_template"] {
            if let Some(h) = comp.resources.get(key)
                && let Ok(bytes) = reader.read_object(*h)
                && let Ok(src) = String::from_utf8(bytes)
            {
                candidates.push(src);
            }
        }
        if let Some(src) = comp.config.get("chat_template").and_then(Value::as_str) {
            candidates.push(src.to_owned());
        }
        if let Some(h) = comp.resources.get("tokenizer_config.json")
            && let Ok(bytes) = reader.read_object(*h)
            && let Ok(val) = serde_json::from_slice::<Value>(&bytes)
            && let Some(src) = val.get("chat_template").and_then(Value::as_str)
        {
            candidates.push(src.to_owned());
        }
    }
    for (idx, obj) in dir.objects.iter().enumerate() {
        if obj.id().contains("chat_template")
            && let Ok(bytes) = reader.read_object(ObjectHandle(idx))
            && let Ok(src) = String::from_utf8(bytes)
        {
            candidates.push(src);
        }
    }
    for src in candidates {
        match JinjaTemplate::new(src, "chat_template".to_owned()) {
            Ok(tmpl) => return Some(tmpl),
            Err(err) => eprintln!("warning: failed to compile chat_template: {err}"),
        }
    }
    None
}

/// Stateful per-stream token decoder buffering multi-byte UTF-8 sequences across BPE tokens.
pub struct StreamTokenDecoder {
    tokenizer: Option<Arc<Tokenizer>>,
    utf8: IncrementalUtf8Decoder,
}

impl StreamTokenDecoder {
    /// Creates a new incremental token decoder wrapping `tokenizer`.
    pub fn new(tokenizer: Option<Arc<Tokenizer>>) -> Self {
        Self {
            tokenizer,
            utf8: IncrementalUtf8Decoder::default(),
        }
    }

    /// Feeds one generated token ID and returns any newly completed valid UTF-8 text.
    pub fn push_token(&mut self, token_id: i32) -> String {
        if let Some(tok) = &self.tokenizer {
            if tok.is_special(token_id) {
                return String::new();
            }
            if let Some(bytes) = tok.token_bytes(token_id) {
                return self.utf8.push(bytes);
            }
        }
        let fallback = [(token_id.rem_euclid(95) + 32) as u8];
        self.utf8.push(&fallback)
    }

    /// Flushes any remaining trailing bytes at end-of-stream.
    pub fn finish(&mut self) -> String {
        self.utf8.finish()
    }

    /// Creates a thread-safe shared decoder for streaming engine token callbacks.
    pub fn new_shared(tokenizer: Option<Arc<Tokenizer>>) -> Arc<std::sync::Mutex<Self>> {
        Arc::new(std::sync::Mutex::new(Self::new(tokenizer)))
    }

    /// Pushes one token into a shared decoder and returns any newly completed UTF-8 text.
    pub fn push_shared(shared: &std::sync::Mutex<Self>, token_id: i32) -> String {
        shared
            .lock()
            .map_or_else(|_| String::new(), |mut d| d.push_token(token_id))
    }

    /// Flushes remaining bytes from a shared decoder at stream completion.
    pub fn finish_shared(shared: &std::sync::Mutex<Self>) -> String {
        shared
            .lock()
            .ok()
            .map(|mut d| d.finish())
            .unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use infernix_text::tokenizer::qwen_tokenizer_pipeline;
    use infernix_text::tokenizer_bytes::bytes_to_unicode_string;

    fn test_tokenizer_with_split_emoji() -> Arc<Tokenizer> {
        let mut vocab = serde_json::Map::new();
        vocab.insert("<|endoftext|>".to_owned(), serde_json::json!(0));
        vocab.insert("a".to_owned(), serde_json::json!(1));
        vocab.insert(bytes_to_unicode_string(&[0x20]), serde_json::json!(2));
        vocab.insert(bytes_to_unicode_string(&[0xF0, 0x9F]), serde_json::json!(3));
        vocab.insert(bytes_to_unicode_string(&[0x98, 0x8A]), serde_json::json!(4));
        let json = serde_json::json!({
            "added_tokens": [
                { "id": 0, "content": "<|endoftext|>", "special": true }
            ],
            "model": {
                "type": "BPE",
                "vocab": vocab,
                "merges": []
            }
        })
        .to_string();
        let pipe = qwen_tokenizer_pipeline(&json).expect("pipeline");
        Arc::new(Tokenizer::from_json(&json, pipe).expect("tokenizer"))
    }

    #[test]
    fn buffers_split_four_byte_emoji_across_tokens_without_fffd() {
        let tok = test_tokenizer_with_split_emoji();
        assert_eq!(tok.token_bytes(3), Some(&[0xF0_u8, 0x9F][..]));
        assert_eq!(tok.token_bytes(4), Some(&[0x98_u8, 0x8A][..]));

        let mut dec = StreamTokenDecoder::new(Some(tok));
        assert_eq!(dec.push_token(0), "");
        assert_eq!(dec.push_token(1), "a");
        assert_eq!(dec.push_token(2), " ");
        assert_eq!(dec.push_token(3), "");
        assert_eq!(dec.push_token(4), "😊");
        assert_eq!(dec.finish(), "");
    }

    #[test]
    fn flushes_incomplete_utf8_sequence_on_finish() {
        let tok = test_tokenizer_with_split_emoji();
        let mut dec = StreamTokenDecoder::new(Some(tok));
        assert_eq!(dec.push_token(3), "");
        assert_eq!(dec.finish(), "\u{FFFD}");
    }
}
