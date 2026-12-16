//! Command-line & `[cli]` TOML option schema for `infernix` (`apps/cli/options.*`).

use std::path::PathBuf;

use infernix_core::kv_format::KvCacheStorage;
use infernix_core::tuning::active_tuning;
use infernix_runtime::fast_paths::FastPath;
use infernix_runtime::types::{
    BeaconPolicy, EngineOptions, KvCapacityPolicy, LogitsDtype, SamplingOverrides,
    SpeculativeOptions,
};

use crate::beacon_options::{BEACON_SCHEMA, try_apply_beacon_flag};

use crate::config_file::{ConfigOption, ConfigProgram, read_program_arguments};
use crate::error::{ProductError, ProductResult};
use crate::option_parse::{
    parse_f32, parse_fast_path_name, parse_kv_cache, parse_kv_capacity, parse_logits_dtype,
    parse_speculative_backend, parse_toggle_bool, parse_u32_pos,
};

#[derive(Debug, Clone)]
pub struct CliOptions {
    pub help_requested: bool,
    pub artifact_path: PathBuf,
    pub lora_path: Option<PathBuf>,
    pub ablate_sidecar_path: Option<PathBuf>,
    pub dynamic_ablation: bool,
    pub beacon: BeaconPolicy,
    pub prompt: String,
    pub messages_path: Option<PathBuf>,
    pub grammar_path: Option<PathBuf>,
    pub json_schema_path: Option<PathBuf>,
    pub regex: Option<String>,
    pub choices: Vec<String>,
    pub json_object: bool,
    pub max_new: u32,
    pub max_context: u32,
    pub max_context_auto: bool,
    pub kv_capacity: KvCapacityPolicy,
    pub kv_cache: KvCacheStorage,
    pub logits_dtype: LogitsDtype,
    pub prefill_chunk: u32,
    pub device: i32,
    pub speculative: SpeculativeOptions,
    pub fast_paths_enabled: bool,
    pub fast_paths: Vec<FastPath>,
    pub fast_path_exclusions: Vec<FastPath>,
    pub reproducible: bool,
    pub sampling: SamplingOverrides,
    pub greedy: bool,
    pub stop_token_ids: Vec<i32>,
    pub stop_strings: Vec<String>,
    pub raw_output: bool,
    pub print_token_ids: bool,
    pub log_colours: Option<bool>,
    pub config_path: Option<String>,
    pub config_arguments: Vec<String>,
}

impl Default for CliOptions {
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
            artifact_path: PathBuf::new(),
            lora_path: None,
            ablate_sidecar_path: None,
            dynamic_ablation: false,
            beacon: BeaconPolicy::default(),
            prompt: String::new(),
            messages_path: None,
            grammar_path: None,
            json_schema_path: None,
            regex: None,
            choices: Vec::new(),
            json_object: false,
            max_new: t.product.cli_default_max_new,
            max_context: t.product.cli_default_max_context,
            max_context_auto: false,
            kv_capacity: KvCapacityPolicy::explicit_capacity(t.product.cli_default_kv_capacity),
            kv_cache,
            logits_dtype,
            prefill_chunk: t.runtime.prefill_chunk_size as u32,
            device: 0,
            speculative: SpeculativeOptions::default(),
            fast_paths_enabled: true,
            fast_paths,
            fast_path_exclusions: Vec::new(),
            reproducible: false,
            sampling: SamplingOverrides::default(),
            greedy: false,
            stop_token_ids: Vec::new(),
            stop_strings: Vec::new(),
            raw_output: false,
            print_token_ids: false,
            log_colours: None,
            config_path: None,
            config_arguments: Vec::new(),
        }
    }
}

impl CliOptions {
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
            concurrency: 1,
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
            apply_ablate_default: self.ablate_sidecar_path.is_some() && !self.dynamic_ablation,
            beacon: self.beacon.clone(),
            ..EngineOptions::default()
        }
    }
}

const CLI_SCHEMA: &[ConfigOption] = &[
    ConfigOption {
        name: "--help",
        takes_value: false,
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
        name: "--prompt",
        takes_value: true,
        repeatable: false,
    },
    ConfigOption {
        name: "--messages",
        takes_value: true,
        repeatable: false,
    },
    ConfigOption {
        name: "--grammar",
        takes_value: true,
        repeatable: false,
    },
    ConfigOption {
        name: "--json-schema",
        takes_value: true,
        repeatable: false,
    },
    ConfigOption {
        name: "--regex",
        takes_value: true,
        repeatable: false,
    },
    ConfigOption {
        name: "--choice",
        takes_value: true,
        repeatable: true,
    },
    ConfigOption {
        name: "--json-object",
        takes_value: false,
        repeatable: false,
    },
    ConfigOption {
        name: "--max-new",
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
        name: "--temperature",
        takes_value: true,
        repeatable: false,
    },
    ConfigOption {
        name: "--top-k",
        takes_value: true,
        repeatable: false,
    },
    ConfigOption {
        name: "--top-p",
        takes_value: true,
        repeatable: false,
    },
    ConfigOption {
        name: "--min-p",
        takes_value: true,
        repeatable: false,
    },
    ConfigOption {
        name: "--presence-penalty",
        takes_value: true,
        repeatable: false,
    },
    ConfigOption {
        name: "--frequency-penalty",
        takes_value: true,
        repeatable: false,
    },
    ConfigOption {
        name: "--seed",
        takes_value: true,
        repeatable: false,
    },
    ConfigOption {
        name: "--greedy",
        takes_value: false,
        repeatable: false,
    },
    ConfigOption {
        name: "--stop-token-id",
        takes_value: true,
        repeatable: true,
    },
    ConfigOption {
        name: "--stop-string",
        takes_value: true,
        repeatable: true,
    },
    ConfigOption {
        name: "--raw-output",
        takes_value: false,
        repeatable: false,
    },
    ConfigOption {
        name: "--print-token-ids",
        takes_value: false,
        repeatable: false,
    },
    ConfigOption {
        name: "--log-colours",
        takes_value: true,
        repeatable: false,
    },
    ConfigOption {
        name: "--tuning-profile",
        takes_value: true,
        repeatable: false,
    },
];

pub fn find_cli_option(name: &str) -> Option<&'static ConfigOption> {
    CLI_SCHEMA.iter().chain(BEACON_SCHEMA.iter()).find(|o| o.name == name)
}

pub fn parse_cli_options(raw_args: &[String]) -> ProductResult<CliOptions> {
    if !raw_args
        .iter()
        .any(|a| a == "--help" || a == "-h" || a == "--version")
    {
        crate::default_model::init_tuning_from_args(raw_args)?;
    }
    let prog = ConfigProgram {
        table: "cli",
        other_table: "serve",
        find_option: &find_cli_option,
    };
    let pa = read_program_arguments(raw_args, &prog)?;
    let mut out = CliOptions {
        artifact_path: PathBuf::from(&pa.model),
        config_path: pa.config_path,
        config_arguments: pa.config_arguments,
        ..CliOptions::default()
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
            "--lora" => out.lora_path = Some(PathBuf::from(next(&mut i, a)?)),
            "--ablate" => out.ablate_sidecar_path = Some(PathBuf::from(next(&mut i, a)?)),
            "--dynamic-ablation" => out.dynamic_ablation = parse_toggle_bool(&next(&mut i, a)?, a)?,
            "--prompt" => out.prompt = next(&mut i, a)?,
            "--messages" => out.messages_path = Some(PathBuf::from(next(&mut i, a)?)),
            "--grammar" => out.grammar_path = Some(PathBuf::from(next(&mut i, a)?)),
            "--json-schema" => out.json_schema_path = Some(PathBuf::from(next(&mut i, a)?)),
            "--regex" => out.regex = Some(next(&mut i, a)?),
            "--choice" => out.choices.push(next(&mut i, a)?),
            "--json-object" => out.json_object = true,
            "--max-new" => out.max_new = parse_u32_pos(&next(&mut i, a)?, a)?,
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
            "--fast-path" => out.fast_paths.push(parse_fast_path_name(&next(&mut i, a)?)?),
            "--no-fast-path" => out.fast_path_exclusions.push(parse_fast_path_name(&next(&mut i, a)?)?),
            "--reproducible" => {
                out.reproducible = true;
                out.fast_paths_enabled = false;
            }
            "--temperature" => out.sampling.temperature = Some(parse_f32(&next(&mut i, a)?, a)?),
            "--top-k" => {
                let v = next(&mut i, a)?;
                out.sampling.top_k = Some(
                    v.parse()
                        .map_err(|_| ProductError::InvalidArgument("invalid --top-k".into()))?,
                );
            }
            "--top-p" => out.sampling.top_p = Some(parse_f32(&next(&mut i, a)?, a)?),
            "--min-p" => out.sampling.min_p = Some(parse_f32(&next(&mut i, a)?, a)?),
            "--presence-penalty" => {
                out.sampling.presence_penalty = Some(parse_f32(&next(&mut i, a)?, a)?)
            }
            "--frequency-penalty" => {
                out.sampling.frequency_penalty = Some(parse_f32(&next(&mut i, a)?, a)?)
            }
            "--seed" => {
                let v = next(&mut i, a)?;
                out.sampling.seed = Some(
                    v.parse()
                        .map_err(|_| ProductError::InvalidArgument("invalid --seed".into()))?,
                );
            }
            "--greedy" => {
                out.greedy = true;
                out.sampling.temperature = Some(0.0);
            }
            "--stop-token-id" => {
                let v = next(&mut i, a)?;
                out.stop_token_ids.push(v.parse().map_err(|_| {
                    ProductError::InvalidArgument("invalid --stop-token-id".into())
                })?);
            }
            "--stop-string" => out.stop_strings.push(next(&mut i, a)?),
            "--raw-output" => out.raw_output = true,
            "--print-token-ids" => out.print_token_ids = true,
            "--log-colours" => out.log_colours = Some(parse_toggle_bool(&next(&mut i, a)?, a)?),
            "--tuning-profile" => { let _ = next(&mut i, a)?; }
            f if try_apply_beacon_flag(&mut out.beacon, f, &mut i, &pa.arguments)? => {}
            other => {
                return Err(ProductError::InvalidArgument(format!(
                    "unknown CLI option '{other}'"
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

pub use crate::default_model::cli_usage_text;
