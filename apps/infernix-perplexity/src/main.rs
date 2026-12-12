//! `infernix-perplexity` causal corpus/text evaluation executable (`apps/perplexity/main.cpp`).

use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use infernix_artifact::reader::ArtifactReader;
use infernix_artifact::schema::ObjectHandle;
use infernix_core::kv_format::KvCacheStorage;
use infernix_models::load_options::EnginePurpose;
use infernix_product::logging::format_pretty_duration;
use infernix_product::option_parse::{parse_kv_cache, parse_logits_dtype, parse_u32_pos};
use infernix_runtime::engine::Engine;
use infernix_runtime::types::{EngineOptions, KvCapacityPolicy, LogitsDtype, ScoreOptions};
use infernix_text::tokenizer::{EncodeOptions, Tokenizer, qwen_tokenizer_pipeline};
use serde_json::{Value, json};

#[derive(Debug)]
struct PplOptions {
    help: bool,
    artifact: PathBuf,
    text: Option<PathBuf>,
    corpus: Option<PathBuf>,
    output: Option<PathBuf>,
    context: u32,
    stride: u32,
    prefill_chunk: u32,
    device: i32,
    kv_cache: KvCacheStorage,
    logits_dtype: LogitsDtype,
    quick: bool,
}

fn usage(argv0: &str) -> String {
    format!(
        "usage: {argv0} [<model.infernix>] (--text FILE | --corpus FILE) [options]\n\
         default model: {} (or set {})\n\
         options: --context N (default 4096), --stride N (default 2048), --prefill-chunk N,\n\
         --device N (default 0), --kv-dtype bf16|int8|fp8|nvfp4|k8v4|vq2|k4v2|bf16p,\n\
         --logits-dtype fp32|bf16, --quick, --output FILE, --help",
        infernix_product::default_model::DEFAULT_MODEL_FILENAME,
        infernix_product::default_model::DEFAULT_MODEL_ENV,
    )
}

fn parse_args(args: &[String]) -> Result<PplOptions, String> {
    let tools_cfg = &infernix_core::tuning::active_tuning().tools;
    let mut opts = PplOptions {
        help: false,
        artifact: PathBuf::new(),
        text: None,
        corpus: None,
        output: None,
        context: tools_cfg.perplexity_context,
        stride: tools_cfg.perplexity_stride,
        prefill_chunk: tools_cfg.perplexity_prefill_chunk,
        device: 0,
        kv_cache: KvCacheStorage::BFloat16,
        logits_dtype: LogitsDtype::Fp32,
        quick: false,
    };
    let mut i = 0usize;
    while i < args.len() {
        let a = &args[i];
        let next = |idx: &mut usize, flag: &str| -> Result<String, String> {
            *idx += 1;
            args.get(*idx)
                .cloned()
                .ok_or_else(|| format!("{flag} requires a value"))
        };
        match a.as_str() {
            "--help" | "-h" => opts.help = true,
            "--text" => opts.text = Some(PathBuf::from(next(&mut i, a)?)),
            "--corpus" => opts.corpus = Some(PathBuf::from(next(&mut i, a)?)),
            "--output" => opts.output = Some(PathBuf::from(next(&mut i, a)?)),
            "--context" => {
                opts.context = parse_u32_pos(&next(&mut i, a)?, a).map_err(|e| e.to_string())?;
            }
            "--stride" => {
                opts.stride = parse_u32_pos(&next(&mut i, a)?, a).map_err(|e| e.to_string())?;
            }
            "--prefill-chunk" => {
                opts.prefill_chunk =
                    parse_u32_pos(&next(&mut i, a)?, a).map_err(|e| e.to_string())?;
            }
            "--device" => {
                opts.device = next(&mut i, a)?
                    .parse()
                    .map_err(|_| "invalid --device".to_owned())?;
            }
            "--kv-dtype" => {
                opts.kv_cache = parse_kv_cache(&next(&mut i, a)?).map_err(|e| e.to_string())?;
            }
            "--logits-dtype" => {
                opts.logits_dtype =
                    parse_logits_dtype(&next(&mut i, a)?).map_err(|e| e.to_string())?;
            }
            "--quick" => opts.quick = true,
            s if !s.starts_with("--") && opts.artifact.as_os_str().is_empty() => {
                opts.artifact = PathBuf::from(s);
            }
            other => return Err(format!("unknown option '{other}'")),
        }
        i += 1;
    }
    if opts.help {
        return Ok(opts);
    }
    if opts.artifact.as_os_str().is_empty() {
        if let Some(def_path) = infernix_product::default_model::resolve_default_model_path() {
            opts.artifact = def_path;
        } else {
            return Err(format!(
                "missing <model.infernix> (default {} not found)",
                infernix_product::default_model::DEFAULT_MODEL_FILENAME
            ));
        }
    }
    if opts.text.is_none() && opts.corpus.is_none() {
        return Err("specify --text FILE or --corpus FILE".into());
    }
    Ok(opts)
}

fn load_tokenizer(path: &Path) -> Option<Tokenizer> {
    let reader = ArtifactReader::open(path).ok()?;
    let idx = reader
        .directory()
        .objects
        .iter()
        .position(|o| o.id().contains("tokenizer") && !o.id().contains("config"))?;
    let bytes = reader.read_object(ObjectHandle(idx)).ok()?;
    let json = String::from_utf8(bytes).ok()?;
    let pipe = qwen_tokenizer_pipeline(&json).ok()?;
    Tokenizer::from_json(&json, pipe).ok()
}

fn encode_doc(tok: Option<&Tokenizer>, text: &str, vocab: usize) -> Result<Vec<i32>, String> {
    if let Some(t) = tok {
        return t
            .encode(text, &EncodeOptions::default())
            .map_err(|e| format!("tokenization failed: {e}"));
    }
    let v = vocab.max(32) as i32;
    Ok(text.bytes().map(|b| i32::from(b) % v).collect())
}

fn load_documents(
    opts: &PplOptions,
    tok: Option<&Tokenizer>,
    vocab: usize,
) -> Result<Vec<Vec<i32>>, String> {
    if let Some(p) = &opts.text {
        let s =
            fs::read_to_string(p).map_err(|e| format!("failed to read '{}': {e}", p.display()))?;
        return Ok(vec![encode_doc(tok, &s, vocab)?]);
    }
    let p = opts.corpus.as_ref().expect("corpus checked");
    let raw =
        fs::read_to_string(p).map_err(|e| format!("failed to read '{}': {e}", p.display()))?;
    let v: Value = serde_json::from_str(&raw).map_err(|e| format!("invalid corpus JSON: {e}"))?;
    let mut docs = Vec::new();
    let entries = if let Some(arr) = v.as_array() {
        arr.clone()
    } else if let Some(arr) = v.get("documents").and_then(Value::as_array) {
        arr.clone()
    } else if let Some(arr) = v.get("tokens").and_then(Value::as_array) {
        let ids: Vec<i32> = arr
            .iter()
            .filter_map(|x| x.as_i64().map(|n| n as i32))
            .collect();
        return Ok(vec![ids]);
    } else {
        return Err("corpus JSON must be an array or have 'documents' / 'tokens'".into());
    };

    for item in entries {
        if let Some(s) = item.as_str() {
            docs.push(encode_doc(tok, s, vocab)?);
        } else if let Some(arr) = item.get("tokens").and_then(Value::as_array) {
            let ids: Vec<i32> = arr
                .iter()
                .filter_map(|x| x.as_i64().map(|n| n as i32))
                .collect();
            docs.push(ids);
        } else if let Some(s) = item.get("text").and_then(Value::as_str) {
            docs.push(encode_doc(tok, s, vocab)?);
        }
        if opts.quick && docs.len() >= 2 {
            break;
        }
    }
    Ok(docs)
}

fn run() -> Result<(), String> {
    if let Err(e) = infernix_core::tuning::load_and_install_default_profile(None) {
        eprintln!("warning: tuning profile load failed: {e}");
    }
    let args: Vec<String> = std::env::args().collect();
    let argv0 = args
        .first()
        .map(String::as_str)
        .unwrap_or("infernix-perplexity");
    let opts = parse_args(if args.len() > 1 { &args[1..] } else { &[] })
        .map_err(|e| format!("{e}\n{}", usage(argv0)))?;
    if opts.help {
        println!("{}", usage(argv0));
        return Ok(());
    }

    let engine_opts = EngineOptions {
        artifact_path: opts.artifact.clone(),
        device_ordinal: opts.device,
        purpose: EnginePurpose::Scoring,
        kv_capacity: KvCapacityPolicy::explicit_capacity(opts.context),
        kv_format: opts.kv_cache,
        max_context_tokens: Some(opts.context),
        prefill_chunk_size: opts.prefill_chunk as usize,
        logits_dtype: opts.logits_dtype,
        ..EngineOptions::default()
    };
    let engine = Engine::start(engine_opts).map_err(|e| format!("engine startup failed: {e}"))?;
    let tok = load_tokenizer(&opts.artifact);
    let docs = load_documents(&opts, tok.as_ref(), engine.metadata().vocab_size)?;

    let ctx = (opts.context as usize).max(2);
    let stride = (opts.stride as usize).max(1).min(ctx - 1);
    let t0 = Instant::now();
    let mut nll_sum = 0.0f64;
    let mut scored_tokens = 0usize;
    let mut windows = 0usize;

    for tokens in &docs {
        if tokens.len() < 2 {
            continue;
        }
        let mut begin = 0usize;
        let mut prev_end = 0usize;
        while begin < tokens.len() {
            let end = (begin + ctx).min(tokens.len());
            let first_target = if prev_end == 0 {
                1usize
            } else {
                prev_end.saturating_sub(begin).max(1)
            };
            if end - begin > first_target {
                let slice = tokens[begin..end].to_vec();
                let res = engine
                    .score(
                        slice,
                        first_target,
                        ScoreOptions {
                            apply_ablate: false,
                        },
                    )
                    .map_err(|e| format!("scoring failed: {e}"))?;
                for lp in &res.token_logprobs {
                    nll_sum += -lp;
                }
                scored_tokens += res.scored_tokens;
                windows += 1;
            }
            if end == tokens.len() || (opts.quick && windows >= 4) {
                break;
            }
            prev_end = end;
            begin += stride;
        }
    }

    if scored_tokens == 0 {
        return Err("no scoreable tokens in input (need at least 2 tokens per document)".into());
    }
    let mean_nll = nll_sum / scored_tokens as f64;
    let perplexity = mean_nll.exp();
    let elapsed = t0.elapsed().as_secs_f64();
    println!(
        "windows={windows} scored_tokens={scored_tokens} mean_nll={mean_nll:.6} perplexity={perplexity:.6} elapsed={}",
        format_pretty_duration(elapsed)
    );

    if let Some(out_path) = &opts.output {
        let payload = json!({
            "windows": windows,
            "scored_tokens": scored_tokens,
            "mean_nll": mean_nll,
            "perplexity": perplexity,
            "elapsed_seconds": elapsed,
        });
        fs::write(
            out_path,
            serde_json::to_string_pretty(&payload).map_err(|e| e.to_string())?,
        )
        .map_err(|e| format!("failed to write '{}': {e}", out_path.display()))?;
    }
    engine.shutdown();
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("error: {msg}");
            ExitCode::FAILURE
        }
    }
}
