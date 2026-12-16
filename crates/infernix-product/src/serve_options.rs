//! Command-line & `[serve]` TOML option schema for `infernix-serve` (`src/serve/serve_options.*`).

use std::path::PathBuf;

use infernix_core::kv_format::KvCacheStorage;
use infernix_core::tuning::active_tuning;
use infernix_models::load_options::EnginePurpose;
use infernix_runtime::fast_paths::FastPath;
use infernix_runtime::types::{
    BeaconPolicy, EngineOptions, KvCapacityPolicy, LogitsDtype, SpeculativeOptions,
};

use crate::beacon_options::{BEACON_SCHEMA, BEACON_USAGE_LINE, try_apply_beacon_flag};

use crate::config_file::{ConfigOption, ConfigProgram, read_program_arguments};
use crate::error::{ProductError, ProductResult};
use crate::option_parse::{
    parse_fast_path_name, parse_kv_cache, parse_kv_capacity, parse_logits_dtype,
    parse_speculative_backend, parse_toggle_bool, parse_u32_pos,
};

pub const DEFAULT_MAX_REQUEST_BYTES: usize = 384 << 20;
pub const DEFAULT_RESPONSE_STORE_RECORDS: usize = 1024;
pub const DEFAULT_RESPONSE_STORE_BYTES: usize = 256 << 20;

#[derive(Debug, Clone)]
pub struct ServeOptions {
    pub help_requested: bool,
    pub plan_path: Option<PathBuf>,
    pub artifact_path: PathBuf,
    pub host: String,
    pub port: u16,
    pub api_key: String,
    pub model_id_override: Option<String>,
    pub causal_scoring: bool,
    pub max_concurrency: u32,
    pub decision_lanes: u32,
    pub max_queued: usize,
    pub max_request_bytes: usize,
    pub response_store_max_records: usize,
    pub response_store_max_bytes: usize,
    pub max_context: u32,
    pub max_context_auto: bool,
    pub kv_capacity: KvCapacityPolicy,
    pub kv_cache: KvCacheStorage,
    pub logits_dtype: LogitsDtype,
    pub prefill_chunk: u32,
    pub device: i32,
    pub speculative: SpeculativeOptions,
    pub lora_path: Option<PathBuf>,
    pub ablate_sidecar_path: Option<PathBuf>,
    pub dynamic_ablation: bool,
    pub beacon: BeaconPolicy,
    pub fast_paths_enabled: bool,
    pub fast_paths: Vec<FastPath>,
    pub fast_path_exclusions: Vec<FastPath>,
    pub reproducible: bool,
    pub allow_prefix_reuse: bool,
    pub prefix_cache_file: Option<PathBuf>,
    pub request_log_jsonl: Option<PathBuf>,
    pub config_path: Option<String>,
    pub config_arguments: Vec<String>,
}

impl Default for ServeOptions {
    fn default() -> Self {
        let t = active_tuning();
        let kv_cache = KvCacheStorage::parse_cli_name(&t.runtime.default_kv_format)
            .unwrap_or(KvCacheStorage::BFloat16);
        let logits_dtype = if t.runtime.default_logits_dtype.eq_ignore_ascii_case("bf16") {
            LogitsDtype::Bf16
        } else {
            LogitsDtype::Fp32
        };
        let fast_paths = t
            .runtime
            .fast_paths
            .iter()
            .filter_map(|s| FastPath::parse(s))
            .collect();
        Self {
            help_requested: false,
            plan_path: None,
            artifact_path: PathBuf::new(),
            host: "127.0.0.1".into(),
            port: t.product.serve_default_port,
            api_key: String::new(),
            model_id_override: None,
            causal_scoring: false,
            max_concurrency: t.runtime.concurrency,
            decision_lanes: t.runtime.decision_lanes,
            max_queued: t.runtime.max_queued,
            max_request_bytes: t.serving.max_request_bytes,
            response_store_max_records: t.serving.response_store_max_records,
            response_store_max_bytes: t.serving.response_store_max_bytes,
            max_context: t.product.serve_default_max_context,
            max_context_auto: false,
            kv_capacity: KvCapacityPolicy::explicit_capacity(t.product.serve_default_kv_capacity),
            kv_cache,
            logits_dtype,
            prefill_chunk: t.runtime.prefill_chunk_size as u32,
            device: 0,
            speculative: SpeculativeOptions::default(),
            lora_path: None,
            ablate_sidecar_path: None,
            dynamic_ablation: false,
            beacon: BeaconPolicy::default(),
            fast_paths_enabled: true,
            fast_paths,
            fast_path_exclusions: Vec::new(),
            reproducible: false,
            allow_prefix_reuse: true,
            prefix_cache_file: None,
            request_log_jsonl: None,
            config_path: None,
            config_arguments: Vec::new(),
        }
    }
}

impl ServeOptions {
    pub fn public_model_id(&self) -> String {
        if let Some(m) = &self.model_id_override
            && !m.is_empty()
        {
            return m.clone();
        }
        self.artifact_path
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| "infernix-model".into())
    }

    pub fn to_engine_options(&self) -> EngineOptions {
        let mut active_fp = if self.fast_paths_enabled && !self.reproducible {
            self.fast_paths.clone()
        } else {
            Vec::new()
        };
        active_fp.retain(|f| !self.fast_path_exclusions.contains(f));
        EngineOptions {
            artifact_path: self.artifact_path.clone(),
            device_ordinal: self.device,
            purpose: if self.causal_scoring {
                EnginePurpose::Scoring
            } else {
                EnginePurpose::Generation
            },
            concurrency: self.max_concurrency,
            decision_lanes: self.decision_lanes,
            max_queued: self.max_queued,
            prefill_chunk_size: self.prefill_chunk.max(1) as usize,
            kv_capacity: self.kv_capacity,
            kv_format: self.kv_cache,
            max_context_tokens: (!self.max_context_auto).then_some(self.max_context),
            speculative: self.speculative.clone(),
            fast_paths: active_fp,
            reproducible: self.reproducible,
            logits_dtype: self.logits_dtype,
            lora: self.lora_path.clone(),
            ablate: self.ablate_sidecar_path.clone(),
            prefix_cache_file: self.prefix_cache_file.clone(),
            apply_ablate_default: self.ablate_sidecar_path.is_some() && !self.dynamic_ablation,
            beacon: self.beacon.clone(),
            ..EngineOptions::default()
        }
    }
}

const SERVE_SCHEMA: &[ConfigOption] = &[
    ConfigOption {
        name: "--help",
        takes_value: false,
        repeatable: false,
    },
    ConfigOption {
        name: "--plan",
        takes_value: true,
        repeatable: false,
    },
    ConfigOption {
        name: "--host",
        takes_value: true,
        repeatable: false,
    },
    ConfigOption {
        name: "--port",
        takes_value: true,
        repeatable: false,
    },
    ConfigOption {
        name: "--api-key",
        takes_value: true,
        repeatable: false,
    },
    ConfigOption {
        name: "--model-id",
        takes_value: true,
        repeatable: false,
    },
    ConfigOption {
        name: "--causal-scoring",
        takes_value: false,
        repeatable: false,
    },
    ConfigOption {
        name: "--max-concurrency",
        takes_value: true,
        repeatable: false,
    },
    ConfigOption {
        name: "--decision-lanes",
        takes_value: true,
        repeatable: false,
    },
    ConfigOption {
        name: "--max-pending-requests",
        takes_value: true,
        repeatable: false,
    },
    ConfigOption {
        name: "--max-request-bytes",
        takes_value: true,
        repeatable: false,
    },
    ConfigOption {
        name: "--max-context",
        takes_value: true,
        repeatable: false,
    },
    ConfigOption {
        name: "--kv-capacity",
        takes_value: true,
        repeatable: false,
    },
    ConfigOption {
        name: "--kv-dtype",
        takes_value: true,
        repeatable: false,
    },
    ConfigOption {
        name: "--logits-dtype",
        takes_value: true,
        repeatable: false,
    },
    ConfigOption {
        name: "--prefill-chunk",
        takes_value: true,
        repeatable: false,
    },
    ConfigOption {
        name: "--device",
        takes_value: true,
        repeatable: false,
    },
    ConfigOption {
        name: "--spec",
        takes_value: true,
        repeatable: false,
    },
    ConfigOption {
        name: "--draft-tokens",
        takes_value: true,
        repeatable: false,
    },
    ConfigOption {
        name: "--ngram-draft-tokens",
        takes_value: true,
        repeatable: false,
    },
    ConfigOption {
        name: "--lora",
        takes_value: true,
        repeatable: false,
    },
    ConfigOption {
        name: "--ablate",
        takes_value: true,
        repeatable: false,
    },
    ConfigOption {
        name: "--dynamic-ablation",
        takes_value: true,
        repeatable: false,
    },
    ConfigOption {
        name: "--fast-path",
        takes_value: true,
        repeatable: true,
    },
    ConfigOption {
        name: "--no-fast-path",
        takes_value: true,
        repeatable: true,
    },
    ConfigOption {
        name: "--reproducible",
        takes_value: false,
        repeatable: false,
    },
    ConfigOption {
        name: "--prefix-reuse",
        takes_value: true,
        repeatable: false,
    },
    ConfigOption {
        name: "--prefix-cache-file",
        takes_value: true,
        repeatable: false,
    },
    ConfigOption {
        name: "--request-log-jsonl",
        takes_value: true,
        repeatable: false,
    },
    ConfigOption {
        name: "--response-store-max-records",
        takes_value: true,
        repeatable: false,
    },
    ConfigOption {
        name: "--response-store-max-bytes",
        takes_value: true,
        repeatable: false,
    },
    ConfigOption {
        name: "--tuning-profile",
        takes_value: true,
        repeatable: false,
    },
];

pub fn find_serve_option(name: &str) -> Option<&'static ConfigOption> {
    SERVE_SCHEMA.iter().chain(BEACON_SCHEMA.iter()).find(|o| o.name == name)
}

pub fn parse_serve_options(raw_args: &[String]) -> ProductResult<ServeOptions> {
    if !raw_args
        .iter()
        .any(|a| a == "--help" || a == "-h" || a == "--version")
    {
        crate::default_model::init_tuning_from_args(raw_args)?;
    }
    let prog = ConfigProgram {
        table: "serve",
        other_table: "cli",
        find_option: &find_serve_option,
    };
    let pa = read_program_arguments(raw_args, &prog)?;
    let mut out = ServeOptions {
        artifact_path: PathBuf::from(&pa.model),
        config_path: pa.config_path,
        config_arguments: pa.config_arguments,
        ..ServeOptions::default()
    };

    let mut kv_explicit = false;
    let mut i = 0usize;
    while i < pa.arguments.len() {
        let a = &pa.arguments[i];
        let next = |idx: &mut usize, flag: &str| -> ProductResult<String> {
            *idx += 1;
            pa.arguments
                .get(*idx)
                .cloned()
                .ok_or_else(|| ProductError::InvalidArgument(format!("{flag} requires a value")))
        };
        match a.as_str() {
            "--help" | "-h" => out.help_requested = true,
            "--plan" => out.plan_path = Some(PathBuf::from(next(&mut i, a)?)),
            "--host" => out.host = next(&mut i, a)?,
            "--port" => {
                let v = next(&mut i, a)?;
                out.port = v
                    .parse()
                    .map_err(|_| ProductError::InvalidArgument(format!("invalid --port '{v}'")))?;
            }
            "--api-key" => out.api_key = next(&mut i, a)?,
            "--model-id" => out.model_id_override = Some(next(&mut i, a)?),
            "--causal-scoring" => out.causal_scoring = true,
            "--max-concurrency" => out.max_concurrency = parse_u32_pos(&next(&mut i, a)?, a)?,
            "--decision-lanes" => {
                let v = next(&mut i, a)?;
                out.decision_lanes = v.parse().map_err(|_| {
                    ProductError::InvalidArgument("invalid --decision-lanes".into())
                })?;
            }
            "--max-pending-requests" => {
                out.max_queued = parse_u32_pos(&next(&mut i, a)?, a)? as usize
            }
            "--max-request-bytes" => {
                out.max_request_bytes = parse_u32_pos(&next(&mut i, a)?, a)? as usize
            }
            "--max-context" => {
                let v = next(&mut i, a)?;
                if v == "auto" {
                    out.max_context_auto = true;
                } else {
                    out.max_context_auto = false;
                    out.max_context = parse_u32_pos(&v, a)?;
                    if !kv_explicit {
                        out.kv_capacity = KvCapacityPolicy::explicit_capacity(out.max_context);
                    }
                }
            }
            "--kv-capacity" => {
                out.kv_capacity = parse_kv_capacity(&next(&mut i, a)?)?;
                kv_explicit = true;
            }
            "--kv-dtype" => out.kv_cache = parse_kv_cache(&next(&mut i, a)?)?,
            "--logits-dtype" => out.logits_dtype = parse_logits_dtype(&next(&mut i, a)?)?,
            "--prefill-chunk" => out.prefill_chunk = parse_u32_pos(&next(&mut i, a)?, a)?,
            "--device" => {
                let v = next(&mut i, a)?;
                out.device = v.parse().map_err(|_| {
                    ProductError::InvalidArgument(format!("invalid --device '{v}'"))
                })?;
            }
            "--spec" => {
                let (b, auto) = parse_speculative_backend(&next(&mut i, a)?)?;
                out.speculative.backend = b;
                out.speculative.backend_auto = auto;
            }
            "--draft-tokens" => {
                let v = next(&mut i, a)?;
                if v == "auto" {
                    out.speculative.draft_tokens_auto = true;
                } else {
                    out.speculative.draft_tokens_auto = false;
                    out.speculative.draft_tokens = parse_u32_pos(&v, a)?;
                }
            }
            "--ngram-draft-tokens" => {
                out.speculative.ngram_draft_tokens = parse_u32_pos(&next(&mut i, a)?, a)?
            }
            "--lora" => out.lora_path = Some(PathBuf::from(next(&mut i, a)?)),
            "--ablate" => out.ablate_sidecar_path = Some(PathBuf::from(next(&mut i, a)?)),
            "--dynamic-ablation" => out.dynamic_ablation = parse_toggle_bool(&next(&mut i, a)?, a)?,
            "--fast-path" => out
                .fast_paths
                .push(parse_fast_path_name(&next(&mut i, a)?)?),
            "--no-fast-path" => out
                .fast_path_exclusions
                .push(parse_fast_path_name(&next(&mut i, a)?)?),
            "--reproducible" => {
                out.reproducible = true;
                out.fast_paths_enabled = false;
            }
            "--prefix-reuse" => out.allow_prefix_reuse = parse_toggle_bool(&next(&mut i, a)?, a)?,
            "--prefix-cache-file" => out.prefix_cache_file = Some(PathBuf::from(next(&mut i, a)?)),
            "--request-log-jsonl" => out.request_log_jsonl = Some(PathBuf::from(next(&mut i, a)?)),
            "--response-store-max-records" => {
                out.response_store_max_records = parse_u32_pos(&next(&mut i, a)?, a)? as usize;
            }
            "--response-store-max-bytes" => {
                out.response_store_max_bytes = parse_u32_pos(&next(&mut i, a)?, a)? as usize;
            }
            "--tuning-profile" => { let _ = next(&mut i, a)?; }
            f if try_apply_beacon_flag(&mut out.beacon, f, &mut i, &pa.arguments)? => {}
            other => {
                return Err(ProductError::InvalidArgument(format!(
                    "unknown serve option '{other}'"
                )));
            }
        }
        i += 1;
    }

    if !out.help_requested && out.artifact_path.as_os_str().is_empty() {
        if let Some(def_path) = crate::default_model::resolve_default_model_path() {
            out.artifact_path = def_path;
        } else {
            return Err(ProductError::InvalidArgument(format!(
                "missing <model.infernix> path (default {} not found)",
                crate::default_model::DEFAULT_MODEL_FILENAME
            )));
        }
    }
    Ok(out)
}

pub fn serve_usage_text(argv0: &str) -> String {
    format!(
        "usage: {argv0} [<model.infernix>] [options]\n\
         default model: {} (or set {})\n\
         options: --config FILE, --plan FILE, --host ADDR, --port N, --api-key KEY,\n\
         --model-id ID, --causal-scoring, --max-concurrency N, --decision-lanes N,\n\
         --max-pending-requests N, --max-request-bytes N, --max-context N|auto,\n\
         --kv-capacity N|auto, --kv-dtype DTYPE, --logits-dtype fp32|bf16,\n\
         --prefill-chunk N, --device N, --spec NAME|auto, --draft-tokens N|auto,\n\
         --ngram-draft-tokens N, --lora DIR, --ablate FILE, --dynamic-ablation on|off,\n\
         --fast-path NAME, --no-fast-path NAME, --reproducible, --prefix-reuse on|off,\n\
         {BEACON_USAGE_LINE},\n\
         --prefix-cache-file FILE, --request-log-jsonl FILE, --help",
        crate::default_model::DEFAULT_MODEL_FILENAME,
        crate::default_model::DEFAULT_MODEL_ENV,
    )
}
