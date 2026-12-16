//! Integration tests for GBNF, Regex, Choice, JSON Object, JSON Schema,
//! incremental bitmasks, rollback/forking, and reasoning framing (`crates/infernix-text`).

use std::sync::Arc;

use infernix_text::grammar::{CompiledGrammar, GrammarCache, OutputConstraint, ReasoningFraming};
use infernix_text::json_schema::prepare_json_schema;
use infernix_text::tokenizer::{Tokenizer, TokenizerPipeline};
use infernix_text::tokenizer_bytes::bytes_to_unicode_string;
use serde_json::{Value, json};

fn test_vocab_tokenizer() -> Tokenizer {
    let mut vocab = serde_json::Map::new();
    for b in 0u8..=255u8 {
        vocab.insert(bytes_to_unicode_string(&[b]), json!(i32::from(b)));
    }
    let extra = [
        ("yes", 256),
        ("no", 257),
        ("maybe", 258),
        ("true", 259),
        ("false", 260),
        ("hello", 261),
    ];
    for (s, id) in extra {
        vocab.insert(s.to_owned(), json!(id));
    }
    let added = vec![
        json!({ "id": 262, "content": "</think>", "special": true }),
        json!({ "id": 263, "content": "<tool_call>", "special": true }),
    ];
    let root = json!({
        "normalizer": Value::Null,
        "added_tokens": added,
        "model": {
            "type": "BPE",
            "byte_fallback": false,
            "ignore_merges": true,
            "vocab": vocab,
            "merges": []
        }
    });
    Tokenizer::from_json(&root.to_string(), TokenizerPipeline::Qwen4).unwrap()
}

fn bit_is_allowed(mask: &[u32], id: i32) -> bool {
    let idx = usize::try_from(id).unwrap();
    ((mask[idx / 32] >> (idx % 32)) & 1) != 0
}

fn drive_tokens(tok: &Tokenizer, g: &Arc<CompiledGrammar>, text: &str) -> bool {
    let mut sess = g.start_session(None);
    for &b in text.as_bytes() {
        let id = i32::from(b);
        if !sess.accept_token(tok, &[], id) {
            return false;
        }
    }
    sess.is_complete()
}

#[test]
fn choice_constraint_token_bitmask_and_rollback() {
    let tok = test_vocab_tokenizer();
    let compiled = Arc::new(
        CompiledGrammar::compile(&OutputConstraint::Choice(vec!["yes".into(), "no".into()]))
            .unwrap(),
    );
    let mut sess = compiled.start_session(None);

    let mut mask = vec![0u32; tok.vocab_size().div_ceil(32)];
    sess.fill_token_bitmask(&tok, &[], &mut mask);
    assert!(!bit_is_allowed(&mask, 262));
    assert!(bit_is_allowed(&mask, 256)); // "yes"
    assert!(bit_is_allowed(&mask, 257)); // "no"
    assert!(!bit_is_allowed(&mask, 258)); // "maybe"
    assert!(bit_is_allowed(&mask, i32::from(b'y')));
    assert!(!bit_is_allowed(&mask, i32::from(b'm')));

    // Non-EOS special tokens (like 262 "</think>") must also be rejected inside permissive Regex(".*").
    let permissive =
        Arc::new(CompiledGrammar::compile(&OutputConstraint::Regex(".*".into())).unwrap());
    let perm_sess = permissive.start_session(None);
    assert!(!perm_sess.can_accept_token(&tok, &[], 262));
    assert!(!perm_sess.can_accept_token(&tok, &[], 263));
    assert!(perm_sess.can_accept_token(&tok, &[], i32::from(b'a')));

    assert!(sess.accept_token(&tok, &[], i32::from(b'y')));
    assert!(!sess.is_complete());
    let forked = sess.clone();
    assert!(sess.accept_token(&tok, &[], i32::from(b'e')));
    assert!(sess.accept_token(&tok, &[], i32::from(b's')));
    assert!(sess.is_complete());
    assert!(!sess.can_accept_token(&tok, &[], i32::from(b's')));

    // Fork stayed at 'y' and rejects 'o'.
    assert!(!forked.can_accept_token(&tok, &[], i32::from(b'o')));
    // Rollback by 2 steps returns to 'y'.
    sess.rollback(2);
    assert!(!sess.is_complete());
    assert!(sess.accept_token(&tok, &[], i32::from(b'e')));
    assert!(sess.accept_token(&tok, &[], i32::from(b's')));
    assert!(sess.is_complete());
}

#[test]
fn regex_constraint_accepts_matches_and_rejects_partial_or_invalid() {
    let tok = test_vocab_tokenizer();
    let compiled = Arc::new(
        CompiledGrammar::compile(&OutputConstraint::Regex("[a-z]+-[0-9]{2,3}".into())).unwrap(),
    );
    assert!(drive_tokens(&tok, &compiled, "abc-12"));
    assert!(drive_tokens(&tok, &compiled, "z-999"));
    assert!(!drive_tokens(&tok, &compiled, "abc-1"));
    assert!(!drive_tokens(&tok, &compiled, "ABC-12"));
    assert!(!drive_tokens(&tok, &compiled, "abc-1234"));
}

#[test]
fn json_object_and_json_schema_constraints_and_errors() {
    let tok = test_vocab_tokenizer();
    let json_obj = Arc::new(CompiledGrammar::compile(&OutputConstraint::JsonObject).unwrap());
    assert!(drive_tokens(
        &tok,
        &json_obj,
        r#"{"a": 1, "b": [true, "x"]}"#
    ));
    assert!(!drive_tokens(&tok, &json_obj, r#"[1, 2, 3]"#));
    assert!(!drive_tokens(&tok, &json_obj, r#"{"a": }"#));

    let schema = json!({
        "type": "object",
        "$defs": {
            "mode": { "type": "string", "enum": ["fast", "exact"] }
        },
        "properties": {
            "name": { "type": "string", "minLength": 1, "maxLength": 8 },
            "count": { "type": "integer", "minimum": 0, "maximum": 99 },
            "flag": { "type": "boolean" },
            "mode": { "$ref": "#/$defs/mode" },
            "tags": { "type": "array", "items": { "type": "string" } }
        },
        "required": ["name", "count", "mode"]
    })
    .to_string();

    let compiled =
        Arc::new(CompiledGrammar::compile(&OutputConstraint::JsonSchema(schema)).unwrap());
    assert!(drive_tokens(
        &tok,
        &compiled,
        r#"{"name":"ok","count":7,"mode":"fast","flag":true,"tags":["a"]}"#
    ));
    assert!(!drive_tokens(
        &tok,
        &compiled,
        r#"{"name":"ok","count":7,"mode":"slow"}"#
    ));
    assert!(!drive_tokens(
        &tok,
        &compiled,
        r#"{"name":"ok","count":"bad","mode":"fast"}"#
    ));

    // Invalid JSON pointer diagnostic reports pointer path.
    assert!(prepare_json_schema("{bad json").is_err());
    let bad_ref = CompiledGrammar::compile(&OutputConstraint::JsonSchema(
        json!({ "type": "object", "properties": { "x": { "$ref": "#/$defs/missing" } } })
            .to_string(),
    ));
    assert!(bad_ref.is_err());
    let err_msg = bad_ref.unwrap_err().to_string();
    assert!(err_msg.contains("/properties/x/$ref"), "got: {err_msg}");
}

#[test]
fn custom_gbnf_reasoning_framing_and_cache() {
    let tok = test_vocab_tokenizer();
    let cache = GrammarCache::new();
    let constraint = OutputConstraint::Gbnf("root ::= \"ok\" | \"done\"".into());
    let g1 = cache.get_or_compile(&constraint).unwrap();
    let g2 = cache.get_or_compile(&constraint).unwrap();
    assert!(Arc::ptr_eq(&g1, &g2));

    let mut sess = g1.start_session(Some(ReasoningFraming {
        close_token: Some(262), // </think>
        separator: "\n".into(),
        withheld_token: Some(263), // <tool_call>
    }));

    // While in reasoning: regular text allowed, withheld_token disallowed.
    assert!(sess.can_accept_token(&tok, &[], i32::from(b'h')));
    assert!(!sess.can_accept_token(&tok, &[], 263));
    assert!(!sess.is_complete());
    assert!(sess.accept_token(&tok, &[], 261)); // "hello"
    assert!(sess.accept_token(&tok, &[], 262)); // </think>
    assert!(!sess.can_accept_token(&tok, &[], i32::from(b'o')));
    assert!(sess.accept_token(&tok, &[], i32::from(b'\n'))); // separator consumed
    // Now grammar enforces "ok" | "done".
    assert!(!sess.can_accept_token(&tok, &[], i32::from(b'x')));
    assert!(sess.accept_token(&tok, &[], i32::from(b'o')));
    assert!(sess.accept_token(&tok, &[], i32::from(b'k')));
    assert!(sess.is_complete());
}

#[test]
fn json_object_fast_bitmask_matches_naive_across_transitions() {
    let mut vocab = serde_json::Map::new();
    for b in 0u8..=255u8 {
        vocab.insert(bytes_to_unicode_string(&[b]), json!(i32::from(b)));
    }
    let samples = [
        "true",
        "false",
        "null",
        "hello",
        "123",
        "\"key\"",
        "val",
        "a\nb",
        "\"hi",
        "hi\"",
        ": \"",
        ", \"",
        "   ",
        "\t\n",
        "abc\"def",
        "42,",
        "} ",
        "{\"a\":1}",
    ];
    for (idx, s) in samples.iter().enumerate() {
        vocab.insert(bytes_to_unicode_string(s.as_bytes()), json!(256 + idx));
    }
    let next_id = 256 + samples.len();
    for i in 0..10_000 {
        vocab.insert(format!("w{i:04}"), json!(next_id + i));
    }
    let eos_id = (next_id + 10_000) as i32;
    let added = vec![json!({ "id": eos_id, "content": "<|im_end|>", "special": true })];
    let root = json!({
        "normalizer": Value::Null,
        "added_tokens": added,
        "model": { "type": "BPE", "byte_fallback": false, "ignore_merges": true, "vocab": vocab, "merges": [] }
    });
    let tok = Tokenizer::from_json(&root.to_string(), TokenizerPipeline::Qwen4).unwrap();
    let json_obj = Arc::new(CompiledGrammar::compile(&OutputConstraint::JsonObject).unwrap());
    let mut sess = json_obj.start_session(None);
    let mut fast_mask = vec![0u32; tok.vocab_size().div_ceil(32)];

    let trace = r#"{"k": "val", "n": 42}"#;
    let eos = [eos_id];
    for (step, &b) in trace.as_bytes().iter().enumerate() {
        sess.fill_token_bitmask(&tok, &eos, &mut fast_mask);
        for id in 0..tok.vocab_size() {
            let expected = sess.can_accept_token(&tok, &eos, id as i32);
            assert_eq!(
                bit_is_allowed(&fast_mask, id as i32),
                expected,
                "bitmask mismatch at step {step} (next={:?}) for id={id} bytes={:?}",
                char::from(b),
                tok.token_bytes(id as i32)
            );
        }
        assert!(sess.accept_token(&tok, &eos, i32::from(b)));
    }
    sess.fill_token_bitmask(&tok, &eos, &mut fast_mask);
    assert!(bit_is_allowed(&fast_mask, eos_id));
}
