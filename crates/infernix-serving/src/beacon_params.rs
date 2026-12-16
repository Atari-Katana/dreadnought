//! Per-request HTTP JSON parsing and validation for Activation Beacon and Sink/Register KV overrides.

use infernix_product::serve_options::ServeOptions;
use infernix_runtime::types::GenerationRequest;
use serde_json::Value;

use crate::error::ApiError;

fn parse_opt_usize(body: &Value, key: &str) -> Result<Option<usize>, ApiError> {
    let Some(val) = body.get(key) else {
        return Ok(None);
    };
    if val.is_null() {
        return Ok(None);
    }
    let n = val
        .as_u64()
        .and_then(|u| usize::try_from(u).ok())
        .ok_or_else(|| ApiError::invalid_request(format!("'{key}' must be a non-negative integer")))?;
    Ok(Some(n))
}

pub fn apply_beacon_overrides(
    body: &Value,
    opts: &ServeOptions,
    req: &mut GenerationRequest,
) -> Result<(), ApiError> {
    if let Some(ratio) = parse_opt_usize(body, "beacon_ratio")? {
        if ratio == 1 {
            return Err(ApiError::invalid_request(
                "'beacon_ratio' must be 0 (disabled) or >= 2",
            ));
        }
        if ratio >= 2 && opts.beacon.adapter_path.is_none() {
            return Err(ApiError::invalid_request(
                "'beacon_ratio' >= 2 requires server startup with --beacon-adapter",
            ));
        }
        req.beacon_ratio = Some(ratio);
    } else if opts.beacon.ratio >= 2 && opts.beacon.adapter_path.is_none() {
        return Err(ApiError::invalid_request(
            "server configured with beacon ratio >= 2 requires --beacon-adapter",
        ));
    }
    if let Some(sink) = parse_opt_usize(body, "kv_sink_tokens")? {
        req.kv_sink_tokens = Some(sink);
    }
    if let Some(win) = parse_opt_usize(body, "kv_window_tokens")? {
        req.kv_window_tokens = Some(win);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use serde_json::json;

    use super::*;

    #[test]
    fn parses_and_validates_beacon_http_overrides() {
        let mut opts = ServeOptions::default();
        let mut req = GenerationRequest::greedy(vec![1, 2], 4);
        apply_beacon_overrides(
            &json!({ "beacon_ratio": 0, "kv_sink_tokens": 4, "kv_window_tokens": 64 }),
            &opts,
            &mut req,
        )
        .unwrap();
        assert_eq!(req.beacon_ratio, Some(0));
        assert_eq!(req.kv_sink_tokens, Some(4));
        assert_eq!(req.kv_window_tokens, Some(64));

        let mut bad_req = GenerationRequest::greedy(vec![1], 1);
        let err_missing = apply_beacon_overrides(&json!({ "beacon_ratio": 4 }), &opts, &mut bad_req)
            .unwrap_err();
        assert!(err_missing.message.contains("--beacon-adapter"));

        opts.beacon.adapter_path = Some(PathBuf::from("/tmp/b.safetensors"));
        apply_beacon_overrides(&json!({ "beacon_ratio": 4 }), &opts, &mut bad_req).unwrap();
        assert_eq!(bad_req.beacon_ratio, Some(4));

        let err_one = apply_beacon_overrides(&json!({ "beacon_ratio": 1 }), &opts, &mut bad_req)
            .unwrap_err();
        assert!(err_one.message.contains("0 (disabled) or >= 2"));

        let err_neg =
            apply_beacon_overrides(&json!({ "kv_sink_tokens": -3 }), &opts, &mut bad_req)
                .unwrap_err();
        assert!(err_neg.message.contains("non-negative integer"));
    }
}
