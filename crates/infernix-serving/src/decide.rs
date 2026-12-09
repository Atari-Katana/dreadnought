//! Infernix `POST /v1/decide` & `/v1/systemone` route handler (`src/serve/decide.h/.cpp`,
//! `decide_http.cpp`), single-token label alphabet builder, and GPU next-token logprob scoring.

use std::collections::HashSet;
use std::sync::Arc;

use axum::Json;
use axum::extract::State;
use infernix_runtime::sampling::log_softmax_row;
use serde_json::{Value, json};

use crate::error::ApiError;
use crate::prompt_bridge::ServingContext;

pub const K_DECIDE_SYSTEM_INSTRUCTION: &str = "Apply the supplied criterion to the supplied evidence. Choose exactly one listed option. \
Respond with only its uppercase letter, with no explanation or reasoning.";

pub const K_DECIDE_MAXIMUM_OPTIONS: usize = 256;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecideLabel {
    pub text: String,
    pub token: i32,
}

fn push_label<F: FnMut(&str) -> Vec<i32>>(
    out: &mut Vec<DecideLabel>,
    used: &mut HashSet<i32>,
    encode: &mut F,
    vocab_size: usize,
    s: String,
) {
    let toks = encode(&s);
    if toks.len() == 1 {
        let tid = toks[0];
        if tid >= 0 && (tid as usize) < vocab_size && used.insert(tid) {
            out.push(DecideLabel {
                text: s,
                token: tid,
            });
        }
    }
}

/// Builds single-token candidate labels in exact reference order: A-Z, a-z, 0-9, AA-ZZ.
pub fn build_decide_alphabet<F>(mut encode: F, vocab_size: usize) -> Vec<DecideLabel>
where
    F: FnMut(&str) -> Vec<i32>,
{
    let mut out = Vec::new();
    let mut used = HashSet::new();
    for c in b'A'..=b'Z' {
        push_label(
            &mut out,
            &mut used,
            &mut encode,
            vocab_size,
            (c as char).to_string(),
        );
    }
    for c in b'a'..=b'z' {
        push_label(
            &mut out,
            &mut used,
            &mut encode,
            vocab_size,
            (c as char).to_string(),
        );
    }
    for c in b'0'..=b'9' {
        push_label(
            &mut out,
            &mut used,
            &mut encode,
            vocab_size,
            (c as char).to_string(),
        );
    }
    for c1 in b'A'..=b'Z' {
        for c2 in b'A'..=b'Z' {
            if out.len() >= K_DECIDE_MAXIMUM_OPTIONS {
                return out;
            }
            push_label(
                &mut out,
                &mut used,
                &mut encode,
                vocab_size,
                format!("{}{}", c1 as char, c2 as char),
            );
        }
    }
    out
}

pub async fn handle_decide(
    State(ctx): State<Arc<ServingContext>>,
    Json(body): Json<Value>,
) -> Result<Json<Value>, ApiError> {
    ctx.require_generation()?;
    let questions = body
        .get("questions")
        .and_then(Value::as_array)
        .filter(|a| !a.is_empty())
        .ok_or_else(|| ApiError::invalid_request("'questions' must be a non-empty array"))?;

    let evidence = body
        .get("state")
        .map(Value::to_string)
        .unwrap_or_else(|| "null".into());
    let vocab = ctx.engine.metadata().vocab_size.max(32);

    let ctx_tok = Arc::clone(&ctx);
    let alphabet = build_decide_alphabet(
        |s| {
            if let Some(t) = &ctx_tok.tokenizer {
                t.encode(s, &Default::default()).unwrap_or_default()
            } else if s.len() == 1 {
                vec![i32::from(s.as_bytes()[0]) % (vocab as i32)]
            } else {
                Vec::new()
            }
        },
        vocab,
    );

    let mut answers = Vec::with_capacity(questions.len());
    for q in questions {
        let qid = q
            .get("id")
            .and_then(Value::as_str)
            .unwrap_or("q")
            .to_owned();
        let kind = q.get("kind").and_then(Value::as_str).unwrap_or("choice");
        let instructions = q
            .get("instructions")
            .map(Value::to_string)
            .unwrap_or_else(|| "\"\"".into());
        let opts = q
            .get("options")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_else(|| match kind {
                "noul" => vec![json!({"name": "true"}), json!({"name": "false"})],
                _ => vec![],
            });
        if opts.is_empty() || opts.len() > alphabet.len() {
            return Err(ApiError::invalid_request(format!(
                "question '{qid}' options count ({}) outside [1, {}]",
                opts.len(),
                alphabet.len()
            )));
        }

        let mut prompt_text = format!(
            "{K_DECIDE_SYSTEM_INSTRUCTION}\nCriterion: {instructions}\nEvidence: {evidence}\nOptions:\n"
        );
        for (i, opt) in opts.iter().enumerate() {
            let name = opt.get("name").and_then(Value::as_str).unwrap_or("");
            let desc = opt.get("description").and_then(Value::as_str).unwrap_or("");
            prompt_text.push_str(&format!("{}. {} {}\n", alphabet[i].text, name, desc));
        }
        prompt_text.push_str("Answer:");

        let prompt_ids = ctx.encode_prompt_text(&prompt_text)?;
        let prompt_len = prompt_ids.len() as u32;
        let eng = Arc::clone(&ctx.engine);
        let logits = tokio::task::spawn_blocking(move || eng.next_token_logits(prompt_ids, false))
            .await
            .map_err(|e| ApiError::internal(format!("decide worker failed: {e}")))?
            .map_err(|e| ApiError::internal(e.to_string()))?;

        let lsm = log_softmax_row(&logits);
        let mut raw_probs = Vec::with_capacity(opts.len());
        let mut mass = 0.0f64;
        for lbl in alphabet.iter().take(opts.len()) {
            let lp = lsm
                .get(lbl.token as usize)
                .copied()
                .unwrap_or(f64::NEG_INFINITY);
            let p = lp.exp();
            mass += p;
            raw_probs.push(p);
        }
        let inv = if mass > 0.0 { 1.0 / mass } else { 0.0 };
        let mut best_idx = 0usize;
        let mut probs_map = serde_json::Map::new();
        for (i, opt) in opts.iter().enumerate() {
            let p_norm = if mass > 0.0 {
                raw_probs[i] * inv
            } else {
                1.0 / (opts.len() as f64)
            };
            if p_norm > raw_probs[best_idx] * inv {
                best_idx = i;
            }
            let key = opt
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or(&alphabet[i].text)
                .to_owned();
            probs_map.insert(key, json!(p_norm));
        }

        let choice_name = opts[best_idx]
            .get("name")
            .and_then(Value::as_str)
            .unwrap_or(&alphabet[best_idx].text)
            .to_owned();
        ctx.metrics.record_done(prompt_len, 0);
        answers.push(json!({
            "id": qid,
            "kind": kind,
            "choice": choice_name,
            "label": alphabet[best_idx].text,
            "probabilities": probs_map,
            "answer_mass": mass,
            "prompt_tokens": prompt_len,
        }));
    }

    Ok(Json(json!({
        "object": "decide.response",
        "model": ctx.model_id,
        "answers": answers,
    })))
}
