//! `infernix-tools` unified auxiliary utilities: artifact inspect/validate,
//! Safetensors->v3 conversion, TOML config generation, GPU benchmarks, and reproducible digest.

mod autotune_cmd;
mod bench_cmd;
mod bench_infer_cmd;
mod bench_kernels_cmd;
mod bench_kernels_helpers;
mod convert_cmd;
mod hf_config;
mod hf_mixers;
mod hf_moe;
mod hf_packing;
mod hf_resources;
mod hf_tensors;
mod hf_vision;
mod inspect_cmd;
mod quantize;

use std::path::PathBuf;
use std::process::ExitCode;

use autotune_cmd::parse_and_run_autotune;
use bench_cmd::{cmd_bench_gpu, cmd_digest};
use bench_infer_cmd::parse_and_run_bench_infer;
use bench_kernels_cmd::parse_and_run_bench_kernels;
use convert_cmd::{cmd_convert_safetensors, cmd_gen_config};
use inspect_cmd::{cmd_inspect, cmd_validate};
use quantize::TargetDType;

fn usage(argv0: &str) -> String {
    format!(
        "usage: {argv0} <subcommand> [options]\n\n\
         subcommands:\n  \
           inspect <artifact.infernix> [--json]\n  \
           validate <artifact.infernix>\n  \
           convert-safetensors --input-dir DIR --output OUT.infernix [--shard-mib N] [--dtype bf16|fp32|fp8|q8|q4|nvfp4]\n  \
           gen-config <artifact.infernix> --out FILE.toml [--device N]\n  \
           bench-gpu [--device N] [--m M] [--n N] [--k K] [--iters N]\n  \
           bench-kernels [--device N] [--iters N] [--warmup N] [--json]\n  \
           bench-infer <artifact.infernix> [--prompt-tokens N] [--max-new N] [--kv-dtype D] [--concurrency N] [--spec M] [--iters N] [--warmup N] [--device N] [--json]\n  \
           digest <artifact.infernix> [--prompt TEXT] [--max-new N] [--device N]\n  \
           autotune <run|list|show|verify|set|reset> [options]\n  \
           --version | --help"
    )
}

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    let argv0 = args.first().map(String::as_str).unwrap_or("infernix-tools");
    let Some(cmd) = args.get(1).map(String::as_str) else {
        return Err(usage(argv0));
    };
    if cmd == "--help" || cmd == "-h" {
        println!("{}", usage(argv0));
        return Ok(());
    }
    if cmd == "--version" {
        println!("infernix-tools {}", env!("CARGO_PKG_VERSION"));
        return Ok(());
    }
    if cmd != "autotune"
        && let Err(e) = infernix_core::tuning::load_and_install_default_profile(None)
    {
        eprintln!("warning: tuning profile load failed: {e}");
    }

    let rest = &args[2..];
    match cmd {
        "inspect" => {
            let mut art = PathBuf::new();
            let mut json_out = false;
            for a in rest {
                if a == "--json" {
                    json_out = true;
                } else if art.as_os_str().is_empty() && !a.starts_with('-') {
                    art = PathBuf::from(a);
                } else {
                    return Err(format!("unknown inspect option '{a}'"));
                }
            }
            if art.as_os_str().is_empty() {
                return Err("inspect requires <artifact.infernix>".into());
            }
            cmd_inspect(&art, json_out)
        }
        "validate" => {
            if rest.len() != 1 || rest[0].starts_with('-') {
                return Err("validate expects exactly <artifact.infernix>".into());
            }
            cmd_validate(&PathBuf::from(&rest[0]))
        }
        "convert-safetensors" => {
            let mut input_dir = PathBuf::new();
            let mut output = PathBuf::new();
            let mut shard_mib: Option<u64> = None;
            let mut dtype = TargetDType::Auto;
            let mut i = 0usize;
            while i < rest.len() {
                let next = |idx: &mut usize| -> Result<String, String> {
                    *idx += 1;
                    rest.get(*idx).cloned().ok_or("missing option value".into())
                };
                match rest[i].as_str() {
                    "--input-dir" => input_dir = PathBuf::from(next(&mut i)?),
                    "--output" => output = PathBuf::from(next(&mut i)?),
                    "--shard-mib" => {
                        let mib: u64 = next(&mut i)?.parse().map_err(|_| "invalid --shard-mib")?;
                        if mib == 0 || mib.checked_mul(1u64 << 20).is_none() {
                            return Err("--shard-mib must be >= 1 without byte overflow".into());
                        }
                        shard_mib = Some(mib);
                    }
                    "--dtype" => dtype = TargetDType::parse(&next(&mut i)?)?,
                    other => return Err(format!("unknown convert-safetensors option '{other}'")),
                }
                i += 1;
            }
            if input_dir.as_os_str().is_empty() || output.as_os_str().is_empty() {
                return Err("convert-safetensors requires --input-dir DIR and --output OUT".into());
            }
            cmd_convert_safetensors(&input_dir, &output, shard_mib, dtype)
        }
        "gen-config" => {
            let mut art = PathBuf::new();
            let mut out = PathBuf::new();
            let mut device = 0i32;
            let mut i = 0usize;
            while i < rest.len() {
                let next = |idx: &mut usize| -> Result<String, String> {
                    *idx += 1;
                    rest.get(*idx).cloned().ok_or("missing option value".into())
                };
                match rest[i].as_str() {
                    "--out" => out = PathBuf::from(next(&mut i)?),
                    "--device" => device = next(&mut i)?.parse().map_err(|_| "invalid --device")?,
                    s if !s.starts_with('-') && art.as_os_str().is_empty() => {
                        art = PathBuf::from(s);
                    }
                    other => return Err(format!("unknown gen-config option '{other}'")),
                }
                i += 1;
            }
            if art.as_os_str().is_empty() || out.as_os_str().is_empty() {
                return Err("gen-config requires <artifact.infernix> and --out FILE.toml".into());
            }
            cmd_gen_config(&art, &out, device)
        }
        "bench-gpu" => {
            let (mut device, mut m, mut n, mut k, mut iters) =
                (0i32, 1usize, 4096usize, 4096usize, 20usize);
            let mut i = 0usize;
            while i < rest.len() {
                let next = |idx: &mut usize| -> Result<String, String> {
                    *idx += 1;
                    rest.get(*idx).cloned().ok_or("missing option value".into())
                };
                match rest[i].as_str() {
                    "--device" => device = next(&mut i)?.parse().map_err(|_| "invalid --device")?,
                    "--m" => m = next(&mut i)?.parse().map_err(|_| "invalid --m")?,
                    "--n" => n = next(&mut i)?.parse().map_err(|_| "invalid --n")?,
                    "--k" => k = next(&mut i)?.parse().map_err(|_| "invalid --k")?,
                    "--iters" => iters = next(&mut i)?.parse().map_err(|_| "invalid --iters")?,
                    other => return Err(format!("unknown bench-gpu option '{other}'")),
                }
                i += 1;
            }
            cmd_bench_gpu(device, m, n, k, iters)
        }
        "bench-infer" => parse_and_run_bench_infer(rest),
        "bench-kernels" => parse_and_run_bench_kernels(rest),
        "autotune" => parse_and_run_autotune(rest),
        "digest" => {
            let mut art = PathBuf::new();
            let mut prompt = String::from("hello");
            let mut max_new = 8u32;
            let mut device = 0i32;
            let mut i = 0usize;
            while i < rest.len() {
                let next = |idx: &mut usize| -> Result<String, String> {
                    *idx += 1;
                    rest.get(*idx).cloned().ok_or("missing option value".into())
                };
                match rest[i].as_str() {
                    "--prompt" => prompt = next(&mut i)?,
                    "--max-new" => {
                        max_new = next(&mut i)?.parse().map_err(|_| "invalid --max-new")?
                    }
                    "--device" => device = next(&mut i)?.parse().map_err(|_| "invalid --device")?,
                    s if !s.starts_with('-') && art.as_os_str().is_empty() => {
                        art = PathBuf::from(s);
                    }
                    other => return Err(format!("unknown digest option '{other}'")),
                }
                i += 1;
            }
            if art.as_os_str().is_empty() {
                return Err("digest requires <artifact.infernix>".into());
            }
            cmd_digest(&art, &prompt, max_new, device)
        }
        other => Err(format!("unknown subcommand '{other}'\n\n{}", usage(argv0))),
    }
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
