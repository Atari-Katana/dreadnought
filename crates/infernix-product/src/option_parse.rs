//! Shared option value parsers across `infernix`, `infernix-serve`, and `infernix-perplexity`.

use infernix_core::kv_format::KvCacheStorage;
use infernix_models::load_options::SpeculativeBackend;
use infernix_runtime::fast_paths::FastPath;
use infernix_runtime::types::{KvCapacityPolicy, LogitsDtype};

use crate::error::{ProductError, ProductResult};

pub fn parse_kv_cache(s: &str) -> ProductResult<KvCacheStorage> {
    match s {
        "bf16" => Ok(KvCacheStorage::BFloat16),
        "int8" | "int8-group64" => Ok(KvCacheStorage::Int8Group64),
        "fp8" | "fp8-e4m3-row256" => Ok(KvCacheStorage::Fp8E4M3Row256),
        "nvfp4" | "nvfp4-group16" => Ok(KvCacheStorage::Nvfp4Group16),
        "k8v4" => Ok(KvCacheStorage::Fp8KeyNvfp4Value),
        "vq2" => Ok(KvCacheStorage::Vq2),
        "k4v2" => Ok(KvCacheStorage::Q4KeyVq2Value),
        "bf16p" | "packed-bf16-p12" => Ok(KvCacheStorage::Bf16Packed),
        _ => Err(ProductError::InvalidArgument(format!(
            "unknown --kv-dtype '{s}'"
        ))),
    }
}

pub const fn kv_cache_cli_name(kv: KvCacheStorage) -> &'static str {
    match kv {
        KvCacheStorage::BFloat16 => "bf16",
        KvCacheStorage::Int8Group64 => "int8",
        KvCacheStorage::Fp8E4M3Row256 => "fp8",
        KvCacheStorage::Nvfp4Group16 => "nvfp4",
        KvCacheStorage::Fp8KeyNvfp4Value => "k8v4",
        KvCacheStorage::Vq2 => "vq2",
        KvCacheStorage::Q4KeyVq2Value => "k4v2",
        KvCacheStorage::Bf16Packed => "bf16p",
    }
}

pub fn parse_logits_dtype(s: &str) -> ProductResult<LogitsDtype> {
    match s {
        "fp32" => Ok(LogitsDtype::Fp32),
        "bf16" => Ok(LogitsDtype::Bf16),
        _ => Err(ProductError::InvalidArgument(format!(
            "unknown --logits-dtype '{s}' (expected fp32 or bf16)"
        ))),
    }
}

pub fn parse_kv_capacity(s: &str) -> ProductResult<KvCapacityPolicy> {
    if s == "auto" {
        return Ok(KvCapacityPolicy::automatic());
    }
    let n: u32 = s
        .parse()
        .map_err(|_| ProductError::InvalidArgument(format!("invalid --kv-capacity '{s}'")))?;
    if n == 0 {
        return Err(ProductError::InvalidArgument(
            "--kv-capacity must be positive".into(),
        ));
    }
    Ok(KvCapacityPolicy::explicit_capacity(n))
}

pub fn parse_speculative_backend(s: &str) -> ProductResult<(SpeculativeBackend, bool)> {
    match s {
        "none" | "off" => Ok((SpeculativeBackend::None, false)),
        "auto" => Ok((SpeculativeBackend::None, true)),
        "mtp" => Ok((SpeculativeBackend::Mtp, false)),
        "dflash" => Ok((SpeculativeBackend::DFlash, false)),
        "dflash2" => Ok((SpeculativeBackend::DFlash2, false)),
        "dspark" => Ok((SpeculativeBackend::DSpark, false)),
        "dspine" => Ok((SpeculativeBackend::DSpine, false)),
        _ => Err(ProductError::InvalidArgument(format!(
            "unknown --spec backend '{s}'"
        ))),
    }
}

pub const fn speculative_backend_name(b: SpeculativeBackend) -> &'static str {
    match b {
        SpeculativeBackend::None => "none",
        SpeculativeBackend::Mtp => "mtp",
        SpeculativeBackend::DFlash => "dflash",
        SpeculativeBackend::DFlash2 => "dflash2",
        SpeculativeBackend::DSpark => "dspark",
        SpeculativeBackend::DSpine => "dspine",
    }
}

pub fn parse_toggle_bool(s: &str, flag: &str) -> ProductResult<bool> {
    match s {
        "on" | "true" | "1" => Ok(true),
        "off" | "false" | "0" => Ok(false),
        _ => Err(ProductError::InvalidArgument(format!(
            "{flag} expects on|off or true|false, got '{s}'"
        ))),
    }
}

pub fn parse_fast_path_name(s: &str) -> ProductResult<FastPath> {
    FastPath::parse(s)
        .ok_or_else(|| ProductError::InvalidArgument(format!("unknown fast-path '{s}'")))
}

pub fn parse_u32_pos(s: &str, flag: &str) -> ProductResult<u32> {
    let n: u32 = s
        .parse()
        .map_err(|_| ProductError::InvalidArgument(format!("{flag}: invalid integer '{s}'")))?;
    if n == 0 {
        return Err(ProductError::InvalidArgument(format!(
            "{flag} must be positive"
        )));
    }
    Ok(n)
}

pub fn parse_f32(s: &str, flag: &str) -> ProductResult<f32> {
    s.parse::<f32>()
        .map_err(|_| ProductError::InvalidArgument(format!("{flag}: invalid float '{s}'")))
}
