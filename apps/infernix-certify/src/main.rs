//! `infernix-certify` IQS-2 top-K KL, top-1 flip, and NLL divergence certification executable.

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use infernix_artifact::reader::ArtifactReader;
use infernix_artifact::schema::ObjectHandle;
use infernix_core::kv_format::KvCacheStorage;
use infernix_models::load_options::EnginePurpose;
use infernix_product::option_parse::{parse_kv_cache, parse_logits_dtype, parse_u32_pos};
use infernix_runtime::engine::Engine;
use infernix_runtime::types::{EngineOptions, KvCapacityPolicy, LogitsDtype};
use infernix_text::tokenizer::{EncodeOptions, Tokenizer, qwen_tokenizer_pipeline};
use serde::{Deserialize, Serialize};
use serde_json::json;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Command {
    Reference,
    Prefill,
    Decode,
    Verify,
}

#[derive(Debug)]
struct CertifyOptions {
    help: bool,
    cmd: Command,
    artifact: PathBuf,
    text: Option<PathBuf>,
    reference: Option<PathBuf>,
    out: Option<PathBuf>,
    context: u32,
    top_k: usize,
    device: i32,
    kv_cache: KvCacheStorage,
    logits_dtype: LogitsDtype,
    reproducible: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct RefPosition {
    pos: usize,
    target_token: i32,
    top1_token: i32,
    target_logprob: f64,
    top_ids: Vec<i32>,
    top_probs: Vec<f64>,
    tail_prob: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ReferenceFile {
    tokens: Vec<i32>,
    vocab_size: usize,
    positions: Vec<RefPosition>,
}

fn usage(argv0: &str) -> String {
    format!(
        "usage:\n  {argv0} reference <model.infernix> --text FILE --out REF.json [--context N] [--top-k N] [--device N]\n  {argv0} prefill|decode|verify <model.infernix> --reference REF.json [--out PREFIX] [--kv-dtype K] [--logits-dtype fp32|bf16] [--reproducible] [--device N]"
    )
}

fn parse_args(args: &[String]) -> Result<CertifyOptions, String> {
    if args.iter().any(|a| a == "--help" || a == "-h") {
        return Ok(CertifyOptions {
            help: true,
            cmd: Command::Reference,
            artifact: PathBuf::new(),
            text: None,
            reference: None,
            out: None,
            context: 512,
            top_k: 256,
            device: 0,
            kv_cache: KvCacheStorage::BFloat16,
            logits_dtype: LogitsDtype::Fp32,
            reproducible: false,
        });
    }
    let Some(sub) = args.first() else {
        return Err("missing subcommand (reference|prefill|decode|verify)".into());
    };
    let cmd = match sub.as_str() {
        "reference" => Command::Reference,
        "prefill" => Command::Prefill,
        "decode" => Command::Decode,
        "verify" => Command::Verify,
        other => return Err(format!("unknown subcommand '{other}'")),
    };
    let mut opts = CertifyOptions {
        help: false,
        cmd,
        artifact: PathBuf::new(),
        text: None,
        reference: None,
        out: None,
        context: 512,
        top_k: 256,
        device: 0,
        kv_cache: KvCacheStorage::BFloat16,
        logits_dtype: LogitsDtype::Fp32,
        reproducible: cmd == Command::Reference,
    };
    let mut i = 1usize;
    while i < args.len() {
        let a = &args[i];
        let next = |idx: &mut usize, flag: &str| -> Result<String, String> {
            *idx += 1;
            args.get(*idx)
                .cloned()
                .ok_or_else(|| format!("{flag} requires a value"))
        };
        match a.as_str() {
            "--text" => opts.text = Some(PathBuf::from(next(&mut i, a)?)),
            "--reference" => opts.reference = Some(PathBuf::from(next(&mut i, a)?)),
            "--out" => opts.out = Some(PathBuf::from(next(&mut i, a)?)),
            "--context" => {
                opts.context = parse_u32_pos(&next(&mut i, a)?, a).map_err(|e| e.to_string())?
            }
            "--top-k" => {
                opts.top_k =
                    parse_u32_pos(&next(&mut i, a)?, a).map_err(|e| e.to_string())? as usize
            }
            "--device" => {
                opts.device = next(&mut i, a)?
                    .parse()
                    .map_err(|_| "invalid --device".to_owned())?
            }
            "--kv-dtype" => {
                opts.kv_cache = parse_kv_cache(&next(&mut i, a)?).map_err(|e| e.to_string())?
            }
            "--logits-dtype" => {
                opts.logits_dtype =
                    parse_logits_dtype(&next(&mut i, a)?).map_err(|e| e.to_string())?
            }
            "--reproducible" => opts.reproducible = true,
            s if !s.starts_with("--") && opts.artifact.as_os_str().is_empty() => {
                opts.artifact = PathBuf::from(s)
            }
            other => return Err(format!("unknown option '{other}'")),
        }
        i += 1;
    }
    if opts.artifact.as_os_str().is_empty() {
        return Err("missing <model.infernix>".into());
    }
    Ok(opts)
}

fn log_softmax_probs(logits: &[f32]) -> Vec<f64> {
    let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut exps = Vec::with_capacity(logits.len());
    let mut sum = 0.0f64;
    for &l in logits {
        let e = (f64::from(l) - f64::from(max_l)).exp();
        sum += e;
        exps.push(e);
    }
    let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
    for e in &mut exps {
        *e *= inv;
    }
    exps
}

fn encode_input(artifact: &Path, text_path: &Path, vocab: usize) -> Result<Vec<i32>, String> {
    let text = fs::read_to_string(text_path)
        .map_err(|e| format!("failed to read '{}': {e}", text_path.display()))?;
    if let Ok(reader) = ArtifactReader::open(artifact)
        && let Some(idx) = reader
            .directory()
            .objects
            .iter()
            .position(|o| o.id().contains("tokenizer") && !o.id().contains("config"))
        && let Ok(bytes) = reader.read_object(ObjectHandle(idx))
        && let Ok(json) = String::from_utf8(bytes)
        && let Ok(pipe) = qwen_tokenizer_pipeline(&json)
        && let Ok(tok) = Tokenizer::from_json(&json, pipe)
    {
        return tok
            .encode(&text, &EncodeOptions::default())
            .map_err(|e| e.to_string());
    }
    let v = vocab.max(32) as i32;
    Ok(text.bytes().map(|b| i32::from(b) % v).collect())
}

fn build_reference(opts: &CertifyOptions, engine: &Engine) -> Result<(), String> {
    let text_path = opts.text.as_ref().ok_or("reference requires --text FILE")?;
    let out_path = opts
        .out
        .as_ref()
        .ok_or("reference requires --out REF.json")?;
    let mut tokens = encode_input(&opts.artifact, text_path, engine.metadata().vocab_size)?;
    if tokens.len() > opts.context as usize {
        tokens.truncate(opts.context as usize);
    }
    if tokens.len() < 2 {
        return Err("input needs at least 2 tokens".into());
    }

    let k = opts.top_k.min(engine.metadata().vocab_size).max(1);
    let mut positions = Vec::with_capacity(tokens.len() - 1);
    for pos in 1..tokens.len() {
        let logits = engine
            .next_token_logits(tokens[..pos].to_vec(), false)
            .map_err(|e| e.to_string())?;
        let probs = log_softmax_probs(&logits);
        let mut ranked: Vec<(usize, f64)> = probs.iter().copied().enumerate().collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
        let top1_token = ranked[0].0 as i32;
        let top_ids: Vec<i32> = ranked.iter().take(k).map(|(id, _)| *id as i32).collect();
        let top_probs: Vec<f64> = ranked.iter().take(k).map(|(_, p)| *p).collect();
        let top_sum: f64 = top_probs.iter().sum();
        let target = tokens[pos];
        let tgt_p = probs
            .get(target as usize)
            .copied()
            .unwrap_or(1e-12)
            .max(1e-12);
        positions.push(RefPosition {
            pos,
            target_token: target,
            top1_token,
            target_logprob: tgt_p.ln(),
            top_ids,
            top_probs,
            tail_prob: (1.0 - top_sum).max(0.0),
        });
    }

    let file = ReferenceFile {
        tokens,
        vocab_size: engine.metadata().vocab_size,
        positions,
    };
    fs::write(
        out_path,
        serde_json::to_string_pretty(&file).map_err(|e| e.to_string())?,
    )
    .map_err(|e| format!("failed to write '{}': {e}", out_path.display()))?;
    println!(
        "wrote {} reference positions to {}",
        file.positions.len(),
        out_path.display()
    );
    Ok(())
}

fn evaluate_arm(opts: &CertifyOptions, engine: &Engine) -> Result<(), String> {
    let ref_path = opts
        .reference
        .as_ref()
        .ok_or("arm requires --reference REF.json")?;
    let raw = fs::read_to_string(ref_path)
        .map_err(|e| format!("failed to read '{}': {e}", ref_path.display()))?;
    let r: ReferenceFile =
        serde_json::from_str(&raw).map_err(|e| format!("invalid reference JSON: {e}"))?;

    let mut csv_lines = vec!["pos,target,ref_top1,cand_top1,flip,kl,delta_nll".to_owned()];
    let mut kl_sum = 0.0f64;
    let mut delta_nll_sum = 0.0f64;
    let mut flips = 0usize;

    for rp in &r.positions {
        let logits = engine
            .next_token_logits(r.tokens[..rp.pos].to_vec(), false)
            .map_err(|e| e.to_string())?;
        let probs = log_softmax_probs(&logits);
        let cand_top1 = probs
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i as i32)
            .unwrap_or(0);
        let flip = cand_top1 != rp.top1_token;
        if flip {
            flips += 1;
        }
        let mut kl = 0.0f64;
        let mut cand_top_mass = 0.0f64;
        for (&tid, &p_ref) in rp.top_ids.iter().zip(rp.top_probs.iter()) {
            let p_c = probs.get(tid as usize).copied().unwrap_or(1e-12).max(1e-12);
            cand_top_mass += p_c;
            if p_ref > 0.0 {
                kl += p_ref * (p_ref / p_c).ln();
            }
        }
        let cand_tail = (1.0 - cand_top_mass).max(1e-12);
        if rp.tail_prob > 1e-12 {
            kl += rp.tail_prob * (rp.tail_prob / cand_tail).ln();
        }
        let cand_tgt = probs
            .get(rp.target_token as usize)
            .copied()
            .unwrap_or(1e-12)
            .max(1e-12);
        let delta_nll = (-cand_tgt.ln()) - (-rp.target_logprob);
        kl_sum += kl;
        delta_nll_sum += delta_nll;
        csv_lines.push(format!(
            "{},{},{},{},{},{kl:.8},{delta_nll:.8}",
            rp.pos,
            rp.target_token,
            rp.top1_token,
            cand_top1,
            u8::from(flip)
        ));
    }

    let n = r.positions.len().max(1) as f64;
    let mean_kl = kl_sum / n;
    let flip_rate = flips as f64 / n;
    let mean_delta_nll = delta_nll_sum / n;
    println!(
        "positions={} mean_kl={mean_kl:.8} top1_flip_rate={flip_rate:.6} mean_delta_nll={mean_delta_nll:.8}",
        r.positions.len()
    );

    if let Some(prefix) = &opts.out {
        let p_str = prefix.to_string_lossy();
        let csv_path = format!("{p_str}.positions.csv");
        let mut f = fs::File::create(&csv_path).map_err(|e| e.to_string())?;
        for line in &csv_lines {
            writeln!(f, "{line}").map_err(|e| e.to_string())?;
        }
        let json_path = format!("{p_str}.json");
        let summary = json!({
            "positions": r.positions.len(),
            "mean_kl": mean_kl,
            "top1_flip_rate": flip_rate,
            "mean_delta_nll": mean_delta_nll,
        });
        fs::write(
            &json_path,
            serde_json::to_string_pretty(&summary).map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    let argv0 = args
        .first()
        .map(String::as_str)
        .unwrap_or("infernix-certify");
    let opts = parse_args(if args.len() > 1 { &args[1..] } else { &[] })
        .map_err(|e| format!("{e}\n{}", usage(argv0)))?;
    if opts.help {
        println!("{}", usage(argv0));
        return Ok(());
    }
    let engine = Engine::start(EngineOptions {
        artifact_path: opts.artifact.clone(),
        device_ordinal: opts.device,
        purpose: EnginePurpose::Scoring,
        kv_capacity: KvCapacityPolicy::explicit_capacity(opts.context),
        kv_format: opts.kv_cache,
        max_context_tokens: Some(opts.context),
        logits_dtype: opts.logits_dtype,
        reproducible: opts.reproducible,
        ..EngineOptions::default()
    })
    .map_err(|e| format!("engine startup failed: {e}"))?;

    let res = match opts.cmd {
        Command::Reference => build_reference(&opts, &engine),
        Command::Prefill | Command::Decode | Command::Verify => evaluate_arm(&opts, &engine),
    };
    engine.shutdown();
    res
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
