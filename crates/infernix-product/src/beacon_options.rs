//! Shared Activation Beacon & Sink/Register KV eviction option schema and parser helpers.

use std::path::PathBuf;

use infernix_runtime::types::BeaconPolicy;

use crate::config_file::ConfigOption;
use crate::error::{ProductError, ProductResult};
use crate::option_parse::parse_u32_pos;

pub const BEACON_SCHEMA: &[ConfigOption] = &[
    ConfigOption {
        name: "--beacon-adapter",
        takes_value: true,
        repeatable: false,
    },
    ConfigOption {
        name: "--beacon-interval",
        takes_value: true,
        repeatable: false,
    },
    ConfigOption {
        name: "--beacon-ratio",
        takes_value: true,
        repeatable: false,
    },
    ConfigOption {
        name: "--kv-sink-tokens",
        takes_value: true,
        repeatable: false,
    },
    ConfigOption {
        name: "--kv-window-tokens",
        takes_value: true,
        repeatable: false,
    },
];

pub const BEACON_USAGE_LINE: &str = "--beacon-adapter FILE, --beacon-interval N, --beacon-ratio N, --kv-sink-tokens N, --kv-window-tokens N";

fn parse_nonneg(v: &str, flag: &str) -> ProductResult<usize> {
    v.parse::<usize>()
        .map_err(|_| ProductError::InvalidArgument(format!("invalid {flag} '{v}'")))
}

pub fn try_apply_beacon_flag(
    policy: &mut BeaconPolicy,
    flag: &str,
    idx: &mut usize,
    args: &[String],
) -> ProductResult<bool> {
    let mut next_val = || -> ProductResult<String> {
        *idx += 1;
        args.get(*idx)
            .cloned()
            .ok_or_else(|| ProductError::InvalidArgument(format!("{flag} requires a value")))
    };
    match flag {
        "--beacon-adapter" => policy.adapter_path = Some(PathBuf::from(next_val()?)),
        "--beacon-interval" => policy.interval = parse_u32_pos(&next_val()?, flag)? as usize,
        "--beacon-ratio" => {
            let r = parse_nonneg(&next_val()?, flag)?;
            if r == 1 {
                return Err(ProductError::InvalidArgument(
                    "--beacon-ratio must be 0 (disabled) or >= 2".into(),
                ));
            }
            policy.ratio = r;
        }
        "--kv-sink-tokens" => policy.kv_sink_tokens = parse_nonneg(&next_val()?, flag)?,
        "--kv-window-tokens" => policy.kv_window_tokens = parse_nonneg(&next_val()?, flag)?,
        _ => return Ok(false),
    }
    Ok(true)
}
