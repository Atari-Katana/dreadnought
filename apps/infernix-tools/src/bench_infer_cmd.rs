//! End-to-end GPU inference benchmark measuring TTFT, prefill tok/s, decode TPS,
//! TPOT, and aggregate concurrent throughput via `Engine::submit`.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use infernix_core::cuda::inspect_device;
use infernix_core::kv_format::KvCacheStorage;
use infernix_models::load_options::SpeculativeBackend;
use infernix_product::option_parse::{
    kv_cache_cli_name, parse_kv_cache, parse_speculative_backend, parse_u32_pos,
};
use infernix_runtime::engine::Engine;
use infernix_runtime::lane_exec::TokenCallback;
use infernix_runtime::sampling::resolve_sampling;
use infernix_runtime::types::{
    EngineOptions, GenerationRequest, KvCapacityPolicy, LogitsDtype, MAX_CONCURRENCY,
    ModelSamplingDefaults, ReasoningBan, SamplingMode, SamplingOverrides, SpeculativeOptions,
    StopPolicy,
};
use serde_json::json;

pub struct BenchInferArgs {
    pub artifact: PathBuf,
    pub prompt_tokens: u32,
    pub max_new: u32,
    pub iters: u32,
    pub warmup: u32,
    pub kv_format: KvCacheStorage,
    pub spec: (SpeculativeBackend, bool),
    pub concurrency: u32,
    pub device: i32,
    pub json: bool,
}

#[derive(Clone, Copy)]
struct Sample {
    ttft_ms: f64,
    total_ms: f64,
    prefill_tok_s: f64,
    decode_tps: f64,
    tpot_ms: f64,
    agg_out_tps: f64,
    e2e_tps: f64,
}

#[derive(Clone, Copy)]
struct Stats {
    mean: f64,
    min: f64,
    p50: f64,
    max: f64,
}

fn summarize(mut xs: Vec<f64>) -> Stats {
    xs.sort_by(f64::total_cmp);
    let n = xs.len() as f64;
    let mean = xs.iter().sum::<f64>() / n;
    let mid = xs.len() / 2;
    let p50 = if xs.len().is_multiple_of(2) {
        0.5 * (xs[mid - 1] + xs[mid])
    } else {
        xs[mid]
    };
    Stats {
        mean,
        min: xs[0],
        p50,
        max: xs[xs.len() - 1],
    }
}

fn parse_args(args: &[String]) -> Result<BenchInferArgs, String> {
    let tools_cfg = &infernix_core::tuning::active_tuning().tools;
    let mut out = BenchInferArgs {
        artifact: PathBuf::new(),
        prompt_tokens: tools_cfg.bench_infer_prompt_tokens,
        max_new: tools_cfg.bench_infer_max_new,
        iters: 3,
        warmup: 1,
        kv_format: KvCacheStorage::BFloat16,
        spec: (SpeculativeBackend::None, false),
        concurrency: 1,
        device: 0,
        json: false,
    };
    let mut i = 0usize;
    while i < args.len() {
        let next = |idx: &mut usize| -> Result<String, String> {
            *idx += 1;
            args.get(*idx)
                .cloned()
                .ok_or_else(|| "missing option value".into())
        };
        match args[i].as_str() {
            "--prompt-tokens" => {
                out.prompt_tokens =
                    parse_u32_pos(&next(&mut i)?, "--prompt-tokens").map_err(|e| e.to_string())?
            }
            "--max-new" => {
                out.max_new =
                    parse_u32_pos(&next(&mut i)?, "--max-new").map_err(|e| e.to_string())?
            }
            "--iters" => {
                out.iters = parse_u32_pos(&next(&mut i)?, "--iters").map_err(|e| e.to_string())?
            }
            "--warmup" => out.warmup = next(&mut i)?.parse().map_err(|_| "invalid --warmup")?,
            "--kv-dtype" => {
                out.kv_format = parse_kv_cache(&next(&mut i)?).map_err(|e| e.to_string())?
            }
            "--spec" => {
                let v = next(&mut i)?;
                out.spec = if v == "ngram" {
                    (SpeculativeBackend::None, true)
                } else {
                    parse_speculative_backend(&v).map_err(|e| e.to_string())?
                };
            }
            "--concurrency" => {
                let c =
                    parse_u32_pos(&next(&mut i)?, "--concurrency").map_err(|e| e.to_string())?;
                if c > MAX_CONCURRENCY {
                    return Err(format!("--concurrency must be in 1..={MAX_CONCURRENCY}"));
                }
                out.concurrency = c;
            }
            "--device" => out.device = next(&mut i)?.parse().map_err(|_| "invalid --device")?,
            "--json" => out.json = true,
            s if !s.starts_with('-') && out.artifact.as_os_str().is_empty() => {
                out.artifact = PathBuf::from(s);
            }
            other => return Err(format!("unknown bench-infer option '{other}'")),
        }
        i += 1;
    }
    if out.artifact.as_os_str().is_empty() {
        return Err("bench-infer requires <artifact.infernix>".into());
    }
    Ok(out)
}

fn build_prompt(prompt_tokens: u32, vocab_size: usize, iter_idx: u32, lane: u32) -> Vec<i32> {
    let safe_vocab = vocab_size.clamp(16, 4096).saturating_sub(8) as u32;
    (0..prompt_tokens)
        .map(|i| {
            let v = (100 + i.wrapping_mul(37) + iter_idx.wrapping_mul(13) + lane.wrapping_mul(7))
                % safe_vocab;
            v as i32
        })
        .collect()
}

fn run_batch(
    engine: &Engine,
    prompt_tokens: u32,
    max_new: u32,
    concurrency: u32,
    iter_idx: u32,
) -> Result<Sample, String> {
    let vocab = engine.metadata().vocab_size;
    let sampling = resolve_sampling(
        ModelSamplingDefaults::default(),
        SamplingMode::Default,
        SamplingOverrides {
            temperature: Some(0.0),
            seed: Some(0),
            ..SamplingOverrides::default()
        },
        false,
        false,
        LogitsDtype::Fp32,
    )
    .map_err(|e| e.to_string())?;

    let t_batch_start = Instant::now();
    let mut active = Vec::with_capacity(concurrency as usize);
    for lane in 0..concurrency {
        let first_ts = Arc::new(Mutex::new(None::<Instant>));
        let ft = Arc::clone(&first_ts);
        let cb: TokenCallback = Box::new(move |_ev| {
            let mut g = ft.lock().unwrap();
            g.get_or_insert_with(Instant::now);
        });
        let req = GenerationRequest {
            prompt_tokens: build_prompt(prompt_tokens, vocab, iter_idx, lane),
            max_tokens: max_new,
            sampling,
            stop: StopPolicy {
                ignore_eos: true,
                ..StopPolicy::default()
            },
            decision: false,
            allow_prefix_reuse: false,
            apply_ablate: None,
            tokenizer: None,
            compiled_grammar: None,
            reasoning_ban: ReasoningBan::inactive(),
            beacon_ratio: None,
            kv_sink_tokens: None,
            kv_window_tokens: None,
        };
        let t_sub = Instant::now();
        let handle = engine.submit(req, Some(cb)).map_err(|e| e.to_string())?;
        active.push((t_sub, first_ts, handle));
    }

    let (mut ttfts, mut totals, mut prefills, mut decodes, mut tpots) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut tot_comp = 0u64;
    for (t_sub, first_ts, handle) in active {
        let res = handle.wait().map_err(|e| e.to_string())?;
        let t_done = Instant::now();
        let t_first = first_ts.lock().unwrap().unwrap_or(t_done);
        let ttft_ms = (t_first - t_sub).as_secs_f64() * 1000.0;
        let total_ms = (t_done - t_sub).as_secs_f64() * 1000.0;
        let decode_ms = (total_ms - ttft_ms).max(1e-6);
        let comp = u64::from(res.completion_tokens);
        tot_comp += comp;
        ttfts.push(ttft_ms.max(1e-3));
        totals.push(total_ms.max(1e-3));
        prefills.push(f64::from(prompt_tokens) / (ttft_ms.max(1e-3) / 1000.0));
        if comp > 1 {
            let steps = (comp - 1) as f64;
            decodes.push(steps / (decode_ms / 1000.0));
            tpots.push(decode_ms / steps);
        } else {
            decodes.push(0.0);
            tpots.push(0.0);
        }
    }
    let batch_s = t_batch_start.elapsed().as_secs_f64().max(1e-6);
    let n = f64::from(concurrency);
    let tot_prompt = u64::from(prompt_tokens) * u64::from(concurrency);
    Ok(Sample {
        ttft_ms: ttfts.iter().sum::<f64>() / n,
        total_ms: totals.iter().sum::<f64>() / n,
        prefill_tok_s: prefills.iter().sum::<f64>() / n,
        decode_tps: decodes.iter().sum::<f64>() / n,
        tpot_ms: tpots.iter().sum::<f64>() / n,
        agg_out_tps: (tot_comp as f64) / batch_s,
        e2e_tps: ((tot_prompt + tot_comp) as f64) / batch_s,
    })
}

pub fn parse_and_run_bench_infer(args: &[String]) -> Result<(), String> {
    let cfg = parse_args(args)?;
    let dev = inspect_device(cfg.device).map_err(|e| e.to_string())?;
    let slot_tokens = cfg
        .prompt_tokens
        .saturating_add(cfg.max_new)
        .saturating_add(64);
    let kv_cap = (slot_tokens.saturating_mul(cfg.concurrency))
        .div_ceil(64)
        .saturating_mul(64)
        .max(256);

    let mut spec = SpeculativeOptions::default();
    spec.backend = cfg.spec.0;
    spec.backend_auto = cfg.spec.1;
    if cfg.spec.1 {
        spec.ngram_draft_tokens = 4;
    }

    let t_load = Instant::now();
    let opts = EngineOptions {
        artifact_path: cfg.artifact.clone(),
        device_ordinal: cfg.device,
        concurrency: cfg.concurrency,
        decision_lanes: 0,
        kv_capacity: KvCapacityPolicy::explicit_capacity(kv_cap),
        kv_format: cfg.kv_format,
        max_context_tokens: Some(slot_tokens),
        speculative: spec,
        logits_dtype: LogitsDtype::Fp32,
        ..EngineOptions::default()
    };
    let engine = Engine::start(opts).map_err(|e| format!("Engine::start failed: {e}"))?;
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
    let weights_mib = (engine.metadata().weights_bytes as f64) / (1024.0 * 1024.0);

    for w in 0..cfg.warmup {
        let _ = run_batch(
            &engine,
            cfg.prompt_tokens,
            cfg.max_new,
            cfg.concurrency,
            1000 + w,
        )?;
    }

    let mut samples = Vec::with_capacity(cfg.iters as usize);
    for it in 0..cfg.iters {
        samples.push(run_batch(
            &engine,
            cfg.prompt_tokens,
            cfg.max_new,
            cfg.concurrency,
            it,
        )?);
    }
    engine.shutdown();

    let ttft = summarize(samples.iter().map(|s| s.ttft_ms).collect());
    let prefill = summarize(samples.iter().map(|s| s.prefill_tok_s).collect());
    let decode = summarize(samples.iter().map(|s| s.decode_tps).collect());
    let tpot = summarize(samples.iter().map(|s| s.tpot_ms).collect());
    let agg_out = summarize(samples.iter().map(|s| s.agg_out_tps).collect());
    let e2e = summarize(samples.iter().map(|s| s.e2e_tps).collect());
    let total = summarize(samples.iter().map(|s| s.total_ms).collect());

    print_report(
        &cfg,
        &dev.name,
        weights_mib,
        load_ms,
        kv_cap,
        ttft,
        prefill,
        decode,
        tpot,
        agg_out,
        e2e,
        total,
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn print_report(
    cfg: &BenchInferArgs,
    gpu_name: &str,
    weights_mib: f64,
    load_ms: f64,
    kv_cap: u32,
    ttft: Stats,
    prefill: Stats,
    decode: Stats,
    tpot: Stats,
    agg_out: Stats,
    e2e: Stats,
    total: Stats,
) {
    let kv = kv_cache_cli_name(cfg.kv_format);
    if cfg.json {
        let doc = json!({
            "artifact": cfg.artifact.display().to_string(),
            "gpu": gpu_name,
            "weights_mib": weights_mib,
            "load_ms": load_ms,
            "prompt_tokens": cfg.prompt_tokens,
            "max_new": cfg.max_new,
            "concurrency": cfg.concurrency,
            "kv_dtype": kv,
            "kv_capacity": kv_cap,
            "iters": cfg.iters,
            "ttft_ms": ttft.mean,
            "ttft_p50_ms": ttft.p50,
            "prefill_tok_s": prefill.mean,
            "decode_tps": decode.mean,
            "decode_p50_tps": decode.p50,
            "tpot_ms": tpot.mean,
            "agg_output_tps": agg_out.mean,
            "e2e_tps": e2e.mean,
            "req_total_ms": total.mean,
        });
        println!("{doc}");
        return;
    }
    let name = Path::new(&cfg.artifact)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("artifact");
    println!(
        "bench-infer model={name} weights={weights_mib:.1} MiB gpu=\"{gpu_name}\" load={load_ms:.1} ms"
    );
    println!(
        "  cfg: prompt={} max_new={} conc={} kv={} (cap={}) warmup={} iters={}",
        cfg.prompt_tokens, cfg.max_new, cfg.concurrency, kv, kv_cap, cfg.warmup, cfg.iters
    );
    println!(
        "  TTFT       : mean={:7.2} ms  (p50={:7.2}, min={:7.2}, max={:7.2})",
        ttft.mean, ttft.p50, ttft.min, ttft.max
    );
    println!(
        "  Prefill    : mean={:7.1} tok/s (p50={:7.1})",
        prefill.mean, prefill.p50
    );
    println!(
        "  Decode TPS : mean={:7.2} tok/s/req (p50={:7.2}, min={:7.2}, max={:7.2})",
        decode.mean, decode.p50, decode.min, decode.max
    );
    println!(
        "  TPOT (ITL) : mean={:7.2} ms/tok (p50={:7.2})",
        tpot.mean, tpot.p50
    );
    println!(
        "  Agg Output : mean={:7.2} tok/s  |  Total E2E Throughput: {:7.1} tok/s",
        agg_out.mean, e2e.mean
    );
}
