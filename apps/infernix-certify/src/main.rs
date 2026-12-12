//! `infernix-certify` IQS-2 top-K KL, top-1 flip, NLL, and llama.cpp `_logits_` certification.

mod llama_kld;

use std::collections::HashMap;
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::{self, BufReader, Read};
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
use llama_kld::{
    BaseHeader, BaseReader, BaseWriter, Summary, compare_base_rows, compare_logits, round_to_bf16,
    round_to_bf16_under_softcap,
};
use serde::{Deserialize, Serialize};
use serde_json::json;

struct Opts {
    cmd: String,
    art: PathBuf,
    flags: HashMap<String, String>,
    repro: bool,
}

#[derive(Serialize, Deserialize)]
struct RefPos {
    pos: usize,
    target_token: i32,
    top1_token: i32,
    target_logprob: f64,
    top_ids: Vec<i32>,
    top_probs: Vec<f64>,
    tail_prob: f64,
}
#[derive(Serialize, Deserialize)]
struct RefFile {
    tokens: Vec<i32>,
    vocab_size: usize,
    positions: Vec<RefPos>,
}

fn err<T, E: std::fmt::Display>(r: Result<T, E>) -> Result<T, String> {
    r.map_err(|e| e.to_string())
}
fn chk(ok: bool, m: &str) -> Result<(), String> {
    if ok { Ok(()) } else { Err(m.into()) }
}
fn wjson(p: impl AsRef<Path>, v: &impl Serialize) -> Result<(), String> {
    err(fs::write(p, err(serde_json::to_string_pretty(v))?))
}

fn usage(b: &str) -> String {
    format!(
        "usage:\n  {b} reference <model.infernix> --text FILE --out REF.json [--format iqs|llama-kld] [--context N] [--chunks N] [--top-k N] [--device N] [--threads N]\n  \
         {b} prefill|decode|verify <model.infernix> --reference REF.json [--out PREFIX] [--kv-dtype K] [--logits-dtype fp32|bf16] [--reproducible] [--device N] [--threads N]\n  \
         {b} llama-base <model.infernix> --out FILE (--text FILE | --tokens-from BASE) [--context N] [--chunks N] [--kv-dtype K] [--logits-dtype fp32|bf16] [--device N] [--threads N]\n  \
         {b} llama-compare --llama-base FILE --logits OTHER --out PREFIX\n  \
         {b} llama-rows --llama-base FILE --rows FILE|- --out PREFIX [--chunks N] [--stride S] [--round-logits bf16|none [--softcap C]] [--label STR]"
    )
}

impl Opts {
    fn get(&self, k: &str) -> Option<&str> {
        self.flags.get(k).map(String::as_str)
    }
    fn req(&self, k: &str, c: &str) -> Result<&Path, String> {
        self.get(k)
            .map(Path::new)
            .ok_or_else(|| format!("{c} requires {k}"))
    }
    fn u32(&self, k: &str, def: u32, pos: bool) -> Result<u32, String> {
        let Some(v) = self.get(k) else { return Ok(def) };
        if pos {
            err(parse_u32_pos(v, k))
        } else {
            v.parse().map_err(|_| format!("bad {k}"))
        }
    }
}

fn parse_args(args: &[String]) -> Result<Opts, String> {
    let sub = args.first().ok_or("missing subcommand")?.as_str();
    let cmds = "reference|prefill|decode|verify|llama-base|llama-compare|llama-rows";
    chk(cmds.split('|').any(|c| c == sub), "unknown subcommand")?;
    let mut o = Opts {
        cmd: sub.into(),
        art: PathBuf::new(),
        flags: HashMap::new(),
        repro: matches!(sub, "reference" | "llama-base"),
    };
    let needs_art = !matches!(sub, "llama-compare" | "llama-rows");
    let vf = "--text|--tokens-from|--reference|--llama-base|--logits|--rows|--out|--label|\
              --format|--context|--chunks|--top-k|--stride|--device|--threads|\
              --kv-dtype|--logits-dtype|--round-logits|--softcap";
    let mut it = args[1..].iter();
    while let Some(a) = it.next() {
        if a == "--reproducible" {
            o.repro = true;
        } else if vf.split('|').any(|f| f == a) {
            let v = it
                .next()
                .cloned()
                .ok_or_else(|| format!("{a} needs value"))?;
            o.flags.insert(a.clone(), v);
        } else if !a.starts_with("--") && needs_art && o.art.as_os_str().is_empty() {
            o.art = PathBuf::from(a);
        } else {
            return Err(format!("unknown option '{a}'"));
        }
    }
    chk(
        !needs_art || !o.art.as_os_str().is_empty(),
        "missing <model>",
    )?;
    if o.get("--format")
        .is_some_and(|f| f != "iqs" && f != "llama-kld")
    {
        return Err("bad --format".into());
    }
    let rl = o.get("--round-logits");
    if rl.is_some_and(|r| r != "bf16" && r != "none") {
        return Err("bad --round-logits".into());
    }
    if let Some(c) = o.get("--softcap") {
        chk(rl == Some("bf16"), "--softcap needs --round-logits bf16")?;
        if !c.parse::<f64>().is_ok_and(|x| x.is_finite() && x > 0.0) {
            return Err("bad --softcap".into());
        }
    }
    if sub != "llama-rows" && o.u32("--stride", 1, true)? != 1 {
        return Err("--stride invalid".into());
    }
    if let Some(t) = o.get("--threads") {
        let _ = err(parse_u32_pos(t, "--threads"))?;
    }
    Ok(o)
}

fn with_engine<R>(
    o: &Opts,
    ctx: u32,
    f: impl FnOnce(&Engine) -> Result<R, String>,
) -> Result<R, String> {
    let kv = o
        .get("--kv-dtype")
        .map_or(Ok(KvCacheStorage::BFloat16), |v| err(parse_kv_cache(v)))?;
    let ld = o
        .get("--logits-dtype")
        .map_or(Ok(LogitsDtype::Fp32), |v| err(parse_logits_dtype(v)))?;
    let dev: i32 = o
        .get("--device")
        .map_or(Ok(0), |v| v.parse().map_err(|_| "bad --device".to_owned()))?;
    if let Some(t) = o.get("--threads") {
        let _ = err(parse_u32_pos(t, "--threads"))?;
    }
    let eng = Engine::start(EngineOptions {
        artifact_path: o.art.clone(),
        device_ordinal: dev,
        purpose: EnginePurpose::Scoring,
        kv_capacity: KvCapacityPolicy::explicit_capacity(ctx),
        kv_format: kv,
        max_context_tokens: Some(ctx),
        logits_dtype: ld,
        reproducible: o.repro,
        ..EngineOptions::default()
    })
    .map_err(|e| format!("engine startup failed: {e}"))?;
    let res = f(&eng);
    eng.shutdown();
    res
}

fn next_probs(eng: &Engine, toks: &[i32]) -> Result<Vec<f64>, String> {
    let logits = err(eng.next_token_logits(toks.to_vec(), false))?;
    let m = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut e: Vec<f64> = logits
        .iter()
        .map(|&l| (f64::from(l) - f64::from(m)).exp())
        .collect();
    let inv = 1.0 / e.iter().sum::<f64>().max(f64::MIN_POSITIVE);
    for x in &mut e {
        *x *= inv;
    }
    Ok(e)
}

fn encode_input(art: &Path, tp: &Path, vocab: usize) -> Result<Vec<i32>, String> {
    let text = err(fs::read_to_string(tp))?;
    if let Ok(r) = ArtifactReader::open(art)
        && let Some(i) = r
            .directory()
            .objects
            .iter()
            .position(|o| o.id().contains("tokenizer") && !o.id().contains("config"))
        && let Ok(b) = r.read_object(ObjectHandle(i))
        && let Ok(j) = String::from_utf8(b)
        && let Ok(p) = qwen_tokenizer_pipeline(&j)
        && let Ok(t) = Tokenizer::from_json(&j, p)
    {
        return err(t.encode(&text, &EncodeOptions::default()));
    }
    let v = vocab.max(32) as i32;
    Ok(text.bytes().map(|b| i32::from(b) % v).collect())
}

fn p_at(p: &[f64], t: i32) -> f64 {
    p.get(t as usize).copied().unwrap_or(1e-12).max(1e-12)
}

fn build_reference(o: &Opts, eng: &Engine) -> Result<(), String> {
    let vocab = eng.metadata().vocab_size;
    let mut toks = encode_input(&o.art, o.req("--text", "reference")?, vocab)?;
    toks.truncate(o.u32("--context", 512, true)? as usize);
    chk(toks.len() >= 2, "input needs at least 2 tokens")?;
    let k = (o.u32("--top-k", 256, true)? as usize).min(vocab).max(1);
    let mut positions = Vec::with_capacity(toks.len() - 1);
    for pos in 1..toks.len() {
        let probs = next_probs(eng, &toks[..pos])?;
        let mut ranked: Vec<(usize, f64)> = probs.iter().copied().enumerate().collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
        let (top_ids, top_probs): (Vec<i32>, Vec<f64>) = ranked
            .into_iter()
            .take(k)
            .map(|(i, p)| (i as i32, p))
            .unzip();
        let tail_prob = (1.0 - top_probs.iter().sum::<f64>()).max(0.0);
        let (tgt, t1, tlp) = (toks[pos], top_ids[0], p_at(&probs, toks[pos]).ln());
        positions.push(RefPos {
            pos,
            target_token: tgt,
            top1_token: t1,
            target_logprob: tlp,
            top_ids,
            top_probs,
            tail_prob,
        });
    }
    let (out, n) = (o.req("--out", "reference")?, positions.len());
    let rf = RefFile {
        tokens: toks,
        vocab_size: vocab,
        positions,
    };
    wjson(out, &rf)?;
    println!("wrote {n} reference positions to {}", out.display());
    Ok(())
}

fn evaluate_arm(o: &Opts, eng: &Engine) -> Result<(), String> {
    let raw = err(fs::read_to_string(o.req("--reference", "arm")?))?;
    let r: RefFile = err(serde_json::from_str(&raw))?;
    let mut csv = String::from("pos,target,ref_top1,cand_top1,flip,kl,delta_nll\n");
    let (mut kl_s, mut dn_s, mut flips) = (0.0f64, 0.0f64, 0usize);
    for rp in &r.positions {
        let probs = next_probs(eng, &r.tokens[..rp.pos])?;
        let top1 = probs
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map_or(0, |(i, _)| i as i32);
        let flip = top1 != rp.top1_token;
        flips += usize::from(flip);
        let (mut kl, mut mass) = (0.0f64, 0.0f64);
        for (&tid, &pr) in rp.top_ids.iter().zip(&rp.top_probs) {
            let pc = p_at(&probs, tid);
            mass += pc;
            if pr > 0.0 {
                kl += pr * (pr / pc).ln();
            }
        }
        if rp.tail_prob > 1e-12 {
            kl += rp.tail_prob * (rp.tail_prob / (1.0 - mass).max(1e-12)).ln();
        }
        let dnll = (-p_at(&probs, rp.target_token).ln()) - (-rp.target_logprob);
        kl_s += kl;
        dn_s += dnll;
        let (p, t, rt1, fl) = (rp.pos, rp.target_token, rp.top1_token, u8::from(flip));
        let _ = writeln!(csv, "{p},{t},{rt1},{top1},{fl},{kl:.8},{dnll:.8}");
    }
    let (np, n) = (r.positions.len(), r.positions.len().max(1) as f64);
    let (mkl, fr, mdn) = (kl_s / n, flips as f64 / n, dn_s / n);
    println!("positions={np} mean_kl={mkl:.8} top1_flip_rate={fr:.6} mean_delta_nll={mdn:.8}");
    if let Some(p) = o.get("--out") {
        err(fs::write(format!("{p}.positions.csv"), csv))?;
        let sum =
            json!({ "positions": np, "mean_kl": mkl, "top1_flip_rate": fr, "mean_delta_nll": mdn });
        wjson(format!("{p}.json"), &sum)?;
    }
    Ok(())
}

fn run_llama_base(o: &Opts) -> Result<(), String> {
    let (out, tp, tf) = (
        o.req("--out", "llama-base")?,
        o.get("--text"),
        o.get("--tokens-from"),
    );
    chk(
        tp.is_some() != tf.is_some(),
        "llama-base takes --text or --tokens-from",
    )?;
    let req_c = o.u32("--chunks", 0, false)? as usize;
    let mut h = match tf {
        Some(p) => BaseReader::open(Path::new(p))?.header,
        None => BaseHeader {
            context: o.u32("--context", 512, true)?,
            vocab: 0,
            chunks: 0,
            tokens: Vec::new(),
        },
    };
    if h.context < 4 || !h.context.is_multiple_of(2) {
        return Err("--context must be >= 4 and even".into());
    }
    with_engine(o, h.context, |eng| {
        let vocab = eng.metadata().vocab_size as i32;
        if h.vocab != 0 && h.vocab != vocab {
            return Err("tokens-from vocab mismatch".into());
        }
        h.vocab = vocab;
        if let Some(text_p) = tp {
            let toks = encode_input(&o.art, Path::new(text_p), vocab as usize)?;
            let whole = toks.len() / (h.context as usize);
            let chunks = if req_c == 0 { whole } else { req_c.min(whole) };
            if chunks == 0 || (req_c != 0 && chunks < req_c) {
                return Err("insufficient tokens".into());
            }
            h.chunks = chunks as i32;
            h.tokens = toks[..chunks * (h.context as usize)].to_vec();
        }
        let (ctx, first) = (h.context as usize, h.first_row() as usize);
        let mut w = BaseWriter::create(out, h.clone())?;
        for c in 0..(h.chunks as usize) {
            let chunk = &h.tokens[c * ctx..(c + 1) * ctx];
            for r in first..=(ctx - 2) {
                w.write_row(&err(eng.next_token_logits(chunk[..=r].to_vec(), false))?)?;
            }
        }
        w.finish()?;
        let meta = json!({ "tool": "infernix-certify", "command": "llama-base", "context": h.context, "chunks": h.chunks, "vocab": h.vocab });
        wjson(format!("{}.json", out.display()), &meta)
    })
}

fn run_llama_eval(o: &Opts, cmp: bool) -> Result<(), String> {
    let arm = if cmp { "llama-compare" } else { "llama-rows" };
    let mut base = BaseReader::open(o.req("--llama-base", arm)?)?;
    let (out, h) = (o.req("--out", arm)?, base.header.clone());
    let mut other = cmp
        .then(|| BaseReader::open(o.req("--logits", arm)?))
        .transpose()?;
    if let Some(ref x) = other
        && h != x.header
    {
        return Err("base/logits mismatch".into());
    }
    let mut rdr: Option<Box<dyn Read>> = if cmp {
        None
    } else if o.req("--rows", arm)? == Path::new("-") {
        Some(Box::new(io::stdin().lock()))
    } else {
        Some(Box::new(BufReader::new(err(File::open(
            o.req("--rows", arm)?,
        ))?)))
    };
    let req_c = if cmp { 0 } else { o.u32("--chunks", 0, false)? };
    let stride = if cmp { 1 } else { o.u32("--stride", 1, true)? } as usize;
    chk(req_c <= h.chunks as u32, "--chunks exceeds base")?;
    let chunks = if req_c == 0 { h.chunks } else { req_c as i32 } as usize;
    let rnd = o.get("--round-logits") == Some("bf16");
    let cap: f64 = o.get("--softcap").map_or(0.0, |s| s.parse().unwrap());
    let (words, first, ctx) = (h.row_words(), h.first_row() as usize, h.context as usize);
    let vocab = h.vocab as usize;
    let idxs: Vec<usize> = (0..(h.rows_per_chunk() as usize)).step_by(stride).collect();
    let row_bytes = idxs
        .len()
        .checked_mul(vocab)
        .and_then(|n| n.checked_mul(4))
        .ok_or("rows chunk buffer overflow")?;
    let (mut buf, mut sum) = (vec![0u8; row_bytes], Summary::default());
    let mut csv = String::from("chunk,position,kld,p_diff,same_top,nll,nll_base,kld_top\n");
    for c in 0..chunks {
        let (bc, toks) = (base.next_chunk()?, &h.tokens[c * ctx..(c + 1) * ctx]);
        let oc = if let Some(ref mut oth) = other {
            Some(oth.next_chunk()?)
        } else {
            rdr.as_mut()
                .unwrap()
                .read_exact(&mut buf)
                .map_err(|_| format!("rows ended chunk {c}"))?;
            None
        };
        for (k, &bi) in idxs.iter().enumerate() {
            let (b_r, tgt) = (&bc[bi * words..(bi + 1) * words], toks[first + bi + 1]);
            let v = if let Some(ref oc) = oc {
                compare_base_rows(b_r, &oc[bi * words..(bi + 1) * words], h.vocab, tgt)?
            } else {
                let mut row: Vec<f32> = buf[k * vocab * 4..(k + 1) * vocab * 4]
                    .chunks_exact(4)
                    .map(|b| f32::from_ne_bytes(b.try_into().unwrap()))
                    .collect();
                if row.iter().any(|&x| x.is_nan() || x == f32::INFINITY) {
                    return Err("NaN/+inf logit".into());
                }
                if rnd {
                    if cap > 0.0 {
                        round_to_bf16_under_softcap(&mut row, cap);
                    } else {
                        round_to_bf16(&mut row);
                    }
                }
                compare_logits(&row, b_r, tgt)?
            };
            sum.add(&v);
            let (p, st) = (first + bi, u8::from(v.same_top));
            let _ = writeln!(
                csv,
                "{c},{p},{},{},{st},{},{},{}",
                v.kld, v.p_diff, v.nll, v.nll_base, v.kld_top
            );
        }
    }
    if let Some(ref mut r) = rdr {
        chk(err(r.read(&mut [0u8; 1]))? == 0, "trailing bytes")?;
    }
    if let Some(ref mut oth) = other {
        oth.finish()?;
    }
    if chunks == h.chunks as usize {
        base.finish()?;
    }
    let (p, text) = (out.to_string_lossy(), sum.text());
    err(fs::write(format!("{p}.summary.txt"), &text))?;
    print!("{text}");
    err(fs::write(format!("{p}.positions.csv"), csv))?;
    let arm_k = if cmp { "llama_compare" } else { "llama_rows" };
    let mut meta = json!({ "tool": "infernix-certify", "arm": arm_k, "context": h.context, "chunks": h.chunks, "vocab": h.vocab, "rows": sum.count, "summary": sum.to_json() });
    if !cmp {
        meta["label"] = json!(o.get("--label").unwrap_or(""));
        meta["chunks_scored"] = json!(chunks);
        meta["stride"] = json!(stride);
    }
    wjson(format!("{p}.json"), &meta)
}

fn run() -> Result<(), String> {
    if let Err(e) = infernix_core::tuning::load_and_install_default_profile(None) {
        eprintln!("warning: tuning profile load failed: {e}");
    }
    let args: Vec<String> = std::env::args().collect();
    let bin = args.first().map_or("infernix-certify", String::as_str);
    if args.iter().any(|a| a == "--help" || a == "-h") {
        println!("{}", usage(bin));
        return Ok(());
    }
    let tail = if args.len() > 1 { &args[1..] } else { &[] };
    let o = parse_args(tail).map_err(|e| format!("{e}\n{}", usage(bin)))?;
    let fmt = o.get("--format").unwrap_or("iqs");
    if fmt == "llama-kld" && o.cmd != "reference" {
        return Err("bad --format".into());
    }
    let def_ctx = infernix_core::tuning::active_tuning().tools.certify_context;
    let ctx = o.u32("--context", def_ctx, true)?;
    match o.cmd.as_str() {
        "llama-base" => run_llama_base(&o),
        "reference" if fmt == "llama-kld" => run_llama_base(&o),
        "llama-compare" => run_llama_eval(&o, true),
        "llama-rows" => run_llama_eval(&o, false),
        "reference" => with_engine(&o, ctx, |e| build_reference(&o, e)),
        _ => with_engine(&o, ctx, |e| evaluate_arm(&o, e)),
    }
}

fn main() -> ExitCode {
    if let Err(msg) = run() {
        eprintln!("error: {msg}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}
