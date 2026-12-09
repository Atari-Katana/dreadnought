//! Causal teacher-forced scoring endpoint (`POST /v1/score`).

use std::sync::Arc;

use axum::Json;
use axum::extract::State;
use infernix_runtime::types::ScoreOptions;
use serde_json::{Value, json};

use crate::error::ApiError;
use crate::prompt_bridge::ServingContext;

pub async fn handle_score(
    State(ctx): State<Arc<ServingContext>>,
    Json(body): Json<Value>,
) -> Result<Json<Value>, ApiError> {
    if !ctx.options.causal_scoring {
        return Err(ApiError::not_supported(
            "scoring_not_enabled",
            "server started without --causal-scoring: start infernix-serve --causal-scoring to use POST /v1/score",
        ));
    }
    let tokens: Vec<i32> = if let Some(arr) = body.get("tokens").and_then(Value::as_array) {
        arr.iter()
            .filter_map(Value::as_i64)
            .map(|x| x as i32)
            .collect()
    } else if let Some(text) = body.get("text").and_then(Value::as_str) {
        ctx.encode_prompt_text(text)?
    } else {
        return Err(ApiError::invalid_request(
            "POST /v1/score requires 'tokens' array or 'text' string",
        ));
    };

    let first_target = body
        .get("first_target")
        .and_then(Value::as_u64)
        .unwrap_or(1) as usize;
    let apply_ablate = body.get("ablate").and_then(Value::as_bool).unwrap_or(false);

    let eng = Arc::clone(&ctx.engine);
    let res = tokio::task::spawn_blocking(move || {
        eng.score(tokens, first_target, ScoreOptions { apply_ablate })
    })
    .await
    .map_err(|e| ApiError::internal(format!("score worker panicked: {e}")))?
    .map_err(|e| ApiError::invalid_request(e.to_string()))?;

    Ok(Json(json!({
        "object": "score.response",
        "model": ctx.model_id,
        "scored_tokens": res.scored_tokens,
        "mean_nll": res.mean_nll,
        "perplexity": res.perplexity,
        "token_logprobs": res.token_logprobs,
    })))
}
