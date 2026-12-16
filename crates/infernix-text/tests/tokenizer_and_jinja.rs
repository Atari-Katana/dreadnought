//! Integration tests for BPE tokenizers (Qwen, Qwen4, Inkling), byte bijection,
//! incremental UTF-8 streaming, and Jinja2 chat templates (`crates/infernix-text`).

use std::collections::BTreeMap;

use infernix_text::jinja::{ChatMessage, JinjaTemplate, lower_messages_roles};
use infernix_text::tokenizer::{
    DecodeOptions, EncodeOptions, IncrementalUtf8Decoder, Tokenizer, TokenizerPipeline,
    qwen_tokenizer_pipeline,
};
use infernix_text::tokenizer_bytes::{
    INKLING_SPLIT_PATTERN, QWEN_SPLIT_PATTERN, byte_to_unicode_char, bytes_to_unicode_string,
    unicode_char_to_byte,
};
use serde_json::{Value, json};

fn build_tokenizer_json(
    pipeline: TokenizerPipeline,
    extra_vocab: &[(&str, i32)],
    merges: &[&str],
    added_tokens: Vec<Value>,
) -> String {
    let mut vocab = serde_json::Map::new();
    for b in 0u8..=255u8 {
        let s = bytes_to_unicode_string(&[b]);
        vocab.insert(s, json!(i32::from(b)));
    }
    for (tok, id) in extra_vocab {
        vocab.insert((*tok).to_owned(), json!(*id));
    }

    let (normalizer, pat, ignore_merges) = match pipeline {
        TokenizerPipeline::Qwen => (json!({ "type": "NFC" }), QWEN_SPLIT_PATTERN, false),
        TokenizerPipeline::Qwen4 => (Value::Null, QWEN_SPLIT_PATTERN, true),
        TokenizerPipeline::Inkling => (Value::Null, INKLING_SPLIT_PATTERN, true),
    };

    json!({
        "normalizer": normalizer,
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                { "type": "Split", "pattern": { "Regex": pat } },
                { "type": "ByteLevel" }
            ]
        },
        "decoder": { "type": "ByteLevel" },
        "added_tokens": added_tokens,
        "model": {
            "type": "BPE",
            "byte_fallback": false,
            "ignore_merges": ignore_merges,
            "vocab": vocab,
            "merges": merges
        }
    })
    .to_string()
}

#[test]
fn gpt2_byte_bijection_roundtrips_all_256_bytes() {
    for b in 0u8..=255u8 {
        let ch = byte_to_unicode_char(b);
        assert_eq!(unicode_char_to_byte(ch), Some(b), "failed for byte {b}");
    }
    assert_eq!(unicode_char_to_byte('\u{0200}'), None);
}

#[test]
fn qwen_pipeline_detection_and_mismatch_rejections() {
    let qwen_json = build_tokenizer_json(TokenizerPipeline::Qwen, &[], &[], vec![]);
    let qwen4_json = build_tokenizer_json(TokenizerPipeline::Qwen4, &[], &[], vec![]);

    assert_eq!(
        qwen_tokenizer_pipeline(&qwen_json).unwrap(),
        TokenizerPipeline::Qwen
    );
    assert_eq!(
        qwen_tokenizer_pipeline(&qwen4_json).unwrap(),
        TokenizerPipeline::Qwen4
    );
    assert!(qwen_tokenizer_pipeline("not json").is_err());

    // Passing a Qwen4 JSON with Qwen pipeline must fail because normalizer is null & ignore_merges=true.
    assert!(Tokenizer::from_json(&qwen4_json, TokenizerPipeline::Qwen).is_err());

    // Passing a Qwen JSON with Inkling pipeline must fail because split regex & normalizer differ.
    assert!(Tokenizer::from_json(&qwen_json, TokenizerPipeline::Inkling).is_err());
}

#[test]
fn qwen_nfc_normalization_bpe_merges_and_roundtrip() {
    // Include merged tokens "he", "ll", "hell", "hello", "Ġw", "world", "Ġworld".
    let extra = [
        ("he", 256),
        ("ll", 257),
        ("hell", 258),
        ("hello", 259),
        ("\u{0120}w", 260),
        ("or", 261),
        ("ld", 262),
        ("orld", 263),
        ("\u{0120}world", 264),
    ];
    let merges = [
        "h e",
        "l l",
        "he ll",
        "hell o",
        "o r",
        "l d",
        "or ld",
        "\u{0120} w",
        "\u{0120}w orld",
    ];
    let added = vec![
        json!({
            "id": 300,
            "content": "<|im_start|>",
            "special": true,
            "lstrip": false,
            "rstrip": false,
            "single_word": false
        }),
        json!({
            "id": 301,
            "content": "<|trim|>",
            "special": false,
            "lstrip": true,
            "rstrip": true,
            "single_word": false
        }),
    ];

    let json_str = build_tokenizer_json(TokenizerPipeline::Qwen, &extra, &merges, added);
    let tok = Tokenizer::from_json(&json_str, TokenizerPipeline::Qwen).unwrap();
    assert_eq!(tok.vocab_size(), 302);
    assert!(tok.is_special(300));
    assert!(!tok.is_special(301));
    assert_eq!(tok.token_to_id("hello"), Some(259));
    assert_eq!(tok.token_bytes(259), Some(b"hello".as_slice()));

    let enc = tok
        .encode("<|im_start|>hello world", &EncodeOptions::default())
        .unwrap();
    assert_eq!(enc, vec![300, 259, 264]);

    let decoded_all = tok.decode(&enc, &DecodeOptions::default()).unwrap();
    assert_eq!(decoded_all, "<|im_start|>hello world");

    let decoded_no_spec = tok
        .decode(
            &enc,
            &DecodeOptions {
                skip_special_tokens: true,
                stop_token_ids: vec![],
            },
        )
        .unwrap();
    assert_eq!(decoded_no_spec, "hello world");

    let stopped = tok
        .decode(
            &enc,
            &DecodeOptions {
                skip_special_tokens: false,
                stop_token_ids: vec![264],
            },
        )
        .unwrap();
    assert_eq!(stopped, "<|im_start|>hello");

    // NFC normalization: "e\u{0301}" (NFD) normalizes to "\u{00e9}" (NFC, 2 UTF-8 bytes 0xC3 0xA9).
    let nfd = tok.encode("e\u{0301}", &EncodeOptions::default()).unwrap();
    let nfc = tok.encode("\u{00e9}", &EncodeOptions::default()).unwrap();
    assert_eq!(nfd, nfc);
    assert_eq!(nfd, vec![0xC3, 0xA9]);

    // Added token lstrip + rstrip trims adjacent whitespace around "<|trim|>".
    let trimmed = tok
        .encode("hi   <|trim|>   yo", &EncodeOptions::default())
        .unwrap();
    assert_eq!(
        trimmed,
        vec![
            i32::from(b'h'),
            i32::from(b'i'),
            301,
            i32::from(b'y'),
            i32::from(b'o')
        ]
    );
}

#[test]
fn qwen4_and_inkling_ignore_merges_and_unicode_categories() {
    let q4_extra = [("hello", 256), ("\u{0120}world", 257)];
    let q4_json = build_tokenizer_json(TokenizerPipeline::Qwen4, &q4_extra, &[], vec![]);
    let q4 = Tokenizer::from_json(&q4_json, TokenizerPipeline::Qwen4).unwrap();
    // Whole pretoken "hello" and " world" resolve directly via vocab lookup without merges!
    let ids = q4.encode("hello world", &EncodeOptions::default()).unwrap();
    assert_eq!(ids, vec![256, 257]);

    // Inkling preserves NFD/NFC distinctions because normalizer is null, and splits numbers/letters.
    let ink_extra = [("world", 256)];
    let ink_json = build_tokenizer_json(TokenizerPipeline::Inkling, &ink_extra, &[], vec![]);
    let ink = Tokenizer::from_json(&ink_json, TokenizerPipeline::Inkling).unwrap();
    let nfd = ink.encode("e\u{0301}", &EncodeOptions::default()).unwrap();
    let nfc = ink.encode("\u{00e9}", &EncodeOptions::default()).unwrap();
    assert_ne!(nfd, nfc);
    assert_eq!(
        ink.decode(&nfd, &DecodeOptions::default()).unwrap(),
        "e\u{0301}"
    );

    let emoji_ids = ink.encode("hi🦀123", &EncodeOptions::default()).unwrap();
    assert_eq!(
        ink.decode(&emoji_ids, &DecodeOptions::default()).unwrap(),
        "hi🦀123"
    );
}

#[test]
fn incremental_utf8_decoder_handles_split_multibyte_sequences() {
    let mut dec = IncrementalUtf8Decoder::default();
    let rocket = "🚀".as_bytes(); // 4 bytes
    let cjk = "界".as_bytes(); // 3 bytes
    assert_eq!(dec.push(&rocket[..2]), "");
    assert_eq!(dec.push(&rocket[2..3]), "");
    let mut chunk = vec![rocket[3]];
    chunk.extend_from_slice(&cjk[..1]);
    assert_eq!(dec.push(&chunk), "🚀");
    assert_eq!(dec.push(&cjk[1..]), "界");
    assert_eq!(dec.finish(), "");

    // Invalid trailing prefix flushes replacement character on finish().
    let mut bad = IncrementalUtf8Decoder::default();
    assert_eq!(bad.push(&[0xF0, 0x9F]), "");
    assert_eq!(bad.finish(), "\u{FFFD}");
}

#[test]
fn jinja_template_renders_qwen_chat_with_tools_and_role_lowering() {
    let src = r#"{%- for message in messages %}
{{- '<|im_start|>' + message.role + '\n' -}}
{%- if message.content is string -%}
{{- message.content | strip -}}
{%- endif -%}
{%- if message.tool_calls -%}
{{- '\n<tool_call>' + (message.tool_calls[0] | tojson) + '</tool_call>' -}}
{%- endif -%}
{{- '<|im_end|>\n' -}}
{%- endfor %}
{%- if add_generation_prompt -%}
{{- '<|im_start|>assistant\n' -}}
{%- endif -%}
{%- if extra.get('tag') and extra.get('tag').startswith('v') -%}
{{- strftime_now('%Y') -}}
{%- endif -%}"#
        .to_owned();

    let tpl = JinjaTemplate::new(src, "qwen_chat.jinja".into()).unwrap();
    let mut msgs = vec![
        ChatMessage {
            role: "developer".into(),
            content: json!("  Be concise.  "),
            tool_calls: None,
            tool_call_id: None,
            name: None,
        },
        ChatMessage {
            role: "user".into(),
            content: json!("Call tool"),
            tool_calls: Some(json!([{"name": "ping", "arguments": {"n": 1}}])),
            tool_call_id: None,
            name: None,
        },
    ];
    lower_messages_roles(&mut msgs, true);
    assert_eq!(msgs[0].role, "system");

    let mut extra = BTreeMap::new();
    extra.insert("tag".to_owned(), "v1".to_owned());
    let ctx = json!({
        "messages": msgs,
        "add_generation_prompt": true,
        "extra": extra
    });
    let out = tpl.render(&ctx).unwrap();
    assert!(
        out.text
            .starts_with("<|im_start|>system\nBe concise.<|im_end|>\n")
    );
    assert!(
        out.text
            .contains("<tool_call>{\"arguments\":{\"n\":1},\"name\":\"ping\"}</tool_call>")
    );
    assert!(out.text.contains("<|im_start|>assistant\n"));
    assert!(!out.literal_spans.is_empty());
}

#[test]
fn qwen35_chat_template_renders_non_thinking_generation_prompt() {
    let fallback = r#"{%- for message in messages -%}{{- '<|im_start|>' + message.role + '\n' + (message.content|strip) + '<|im_end|>\n' -}}{%- endfor -%}{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\n' -}}{%- if enable_thinking is defined and enable_thinking is false -%}{{- '<think>\n\n</think>\n\n' -}}{%- else -%}{{- '<think>\n' -}}{%- endif -%}{%- endif -%}"#;
    let model_tmpl =
        std::path::Path::new("/home/davidjackson/models/Qwen3.5-9B/chat_template.jinja");
    let src = if model_tmpl.exists() {
        std::fs::read_to_string(model_tmpl).expect("read Qwen3.5 chat_template.jinja")
    } else {
        fallback.to_owned()
    };

    let tpl = JinjaTemplate::new(src, "chat_template".to_owned()).expect("compile Qwen3.5 jinja");
    let ctx = json!({
        "messages": [
            { "role": "system", "content": "You are Companion." },
            { "role": "user", "content": "Hello!" }
        ],
        "tools": [],
        "add_generation_prompt": true,
        "enable_thinking": false
    });
    let out = tpl.render(&ctx).expect("render Qwen3.5 template");
    assert!(
        out.text
            .ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"),
        "expected closed empty <think> block when enable_thinking=false, got tail: {:?}",
        &out.text[out.text.len().saturating_sub(80)..]
    );
}
