//! `infernix-tools autotune` CLI subcommands (`run`, `list`, `show`, `verify`, `set`, `reset`).

use std::path::PathBuf;

use infernix_autotune::{AutotuneRequest, TuneMode, run_autotune};
use infernix_core::tuning::{
    TunableBounds, TuningDomain, TuningProfile, TuningValue, active_tuning, all_descriptors,
    default_profile_path, find_descriptor, load_and_install_default_profile, load_profile,
    reset_tuning, save_profile,
};
use serde_json::json;

pub fn autotune_usage() -> &'static str {
    "infernix-tools autotune <action> [options]\n\n\
     actions:\n  \
       run [--mode quick|standard|exhaustive] [--domain NAME]... [--key KEY]... [--device N] [--model PATH] [--output PATH] [--dry-run] [--json]\n  \
       list [--domain NAME] [--json]\n  \
       show [--profile PATH] [--json]\n  \
       verify [--profile PATH] [--json]\n  \
       set <key> <value> [--profile PATH]\n  \
       reset [--profile PATH]"
}

pub fn parse_and_run_autotune(args: &[String]) -> Result<(), String> {
    let Some(action) = args.first().map(String::as_str) else {
        return Err(autotune_usage().to_owned());
    };
    if action == "--help" || action == "-h" {
        println!("{}", autotune_usage());
        return Ok(());
    }
    let rest = &args[1..];
    match action {
        "run" => cmd_run(rest),
        "list" => cmd_list(rest),
        "show" => cmd_show(rest),
        "verify" => cmd_verify(rest),
        "set" => cmd_set(rest),
        "reset" => cmd_reset(rest),
        other => Err(format!(
            "unknown autotune action '{other}'\n\n{}",
            autotune_usage()
        )),
    }
}

fn next_arg(args: &[String], idx: &mut usize, flag: &str) -> Result<String, String> {
    *idx += 1;
    args.get(*idx)
        .cloned()
        .ok_or_else(|| format!("{flag} requires a value"))
}

fn cmd_run(args: &[String]) -> Result<(), String> {
    let mut req = AutotuneRequest::default();
    let mut json_out = false;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--mode" => {
                let raw = next_arg(args, &mut i, "--mode")?;
                req.mode = TuneMode::parse(&raw).map_err(|e| e.to_string())?;
            }
            "--domain" => {
                let raw = next_arg(args, &mut i, "--domain")?;
                let d =
                    TuningDomain::parse(&raw).ok_or_else(|| format!("unknown domain '{raw}'"))?;
                req.domains.push(d);
            }
            "--key" => {
                let k = next_arg(args, &mut i, "--key")?;
                req.keys.push(k);
            }
            "--device" => {
                req.device = next_arg(args, &mut i, "--device")?
                    .parse()
                    .map_err(|_| "invalid --device")?;
            }
            "--model" => req.model_path = Some(PathBuf::from(next_arg(args, &mut i, "--model")?)),
            "--output" | "--profile" => {
                let flag = args[i].clone();
                req.output_path = Some(PathBuf::from(next_arg(args, &mut i, &flag)?));
            }
            "--dry-run" => req.dry_run = true,
            "--json" => json_out = true,
            other => return Err(format!("unknown autotune run option '{other}'")),
        }
        i += 1;
    }

    let report = run_autotune(&req).map_err(|e| e.to_string())?;
    if json_out {
        println!(
            "{}",
            serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?
        );
    } else {
        println!(
            "autotune completed in {:.1} ms (mode={}, gpu='{}', tuners={}, dry_run={})",
            report.elapsed_ms,
            report.profile.mode,
            report.profile.hardware.gpu_name,
            report.executed_tuners.len(),
            report.dry_run
        );
        for m in &report.profile.measurements {
            println!(
                "  {:<24} {:>9.3} -> {:>9.3} {:<6} ({:.2}x)  {}",
                m.tuner_id, m.baseline_score, m.tuned_score, m.metric_unit, m.speedup, m.notes
            );
        }
        if let Some(p) = &report.saved_path {
            println!("saved profile: {}", p.display());
        }
    }
    Ok(())
}

fn cmd_list(args: &[String]) -> Result<(), String> {
    let mut domain_filter: Option<TuningDomain> = None;
    let mut json_out = false;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--domain" => {
                let raw = next_arg(args, &mut i, "--domain")?;
                domain_filter = Some(
                    TuningDomain::parse(&raw).ok_or_else(|| format!("unknown domain '{raw}'"))?,
                );
            }
            "--json" => json_out = true,
            other => return Err(format!("unknown autotune list option '{other}'")),
        }
        i += 1;
    }
    let items: Vec<_> = all_descriptors()
        .iter()
        .filter(|d| domain_filter.is_none_or(|f| d.domain == f))
        .collect();
    if json_out {
        println!(
            "{}",
            serde_json::to_string_pretty(&items).map_err(|e| e.to_string())?
        );
    } else {
        println!("{} tunable parameters:", items.len());
        for d in items {
            println!("  {:<42} [{}] {}", d.key, d.tuner_id, d.description);
        }
    }
    Ok(())
}

fn parse_optional_profile(
    args: &[String],
    cmd_name: &str,
) -> Result<(Option<PathBuf>, bool), String> {
    let mut path = None;
    let mut json_out = false;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--profile" => path = Some(PathBuf::from(next_arg(args, &mut i, "--profile")?)),
            "--json" => json_out = true,
            other => return Err(format!("unknown autotune {cmd_name} option '{other}'")),
        }
        i += 1;
    }
    Ok((path, json_out))
}

fn cmd_show(args: &[String]) -> Result<(), String> {
    let (explicit, json_out) = parse_optional_profile(args, "show")?;
    let loaded =
        load_and_install_default_profile(explicit.as_deref()).map_err(|e| e.to_string())?;
    let profile_path = explicit.or_else(default_profile_path);
    let profile = profile_path
        .as_ref()
        .filter(|p| p.is_file())
        .and_then(|p| load_profile(p).ok());
    let active = active_tuning();

    if json_out {
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "loaded_from": loaded,
                "profile_path": profile_path,
                "config": &*active,
                "profile": profile,
            }))
            .map_err(|e| e.to_string())?
        );
    } else {
        println!(
            "profile_path: {}",
            profile_path
                .as_ref()
                .map_or_else(|| "<none>".to_owned(), |p| p.display().to_string())
        );
        for d in all_descriptors() {
            let v = active.get(d.key).map_err(|e| e.to_string())?;
            println!("  {} = {:?}", d.key, v);
        }
    }
    Ok(())
}

fn cmd_verify(args: &[String]) -> Result<(), String> {
    let (explicit, json_out) = parse_optional_profile(args, "verify")?;
    let path = explicit
        .or_else(default_profile_path)
        .ok_or("no tuning profile path configured")?;
    let profile = load_profile(&path).map_err(|e| e.to_string())?;
    profile.config.validate().map_err(|errs| errs.join("; "))?;
    if json_out {
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "ok": true,
                "path": path,
                "schema_version": profile.schema_version,
                "mode": profile.mode,
                "measurement_count": profile.measurements.len(),
                "hardware": profile.hardware,
            }))
            .map_err(|e| e.to_string())?
        );
    } else {
        println!(
            "verified {} (mode={}, gpu='{}', measurements={})",
            path.display(),
            profile.mode,
            profile.hardware.gpu_name,
            profile.measurements.len()
        );
    }
    Ok(())
}

fn parse_value_for_key(key: &str, raw: &str) -> Result<TuningValue, String> {
    let desc = find_descriptor(key).ok_or_else(|| format!("unknown tunable key '{key}'"))?;
    match desc.bounds {
        TunableBounds::Bool => {
            let b: bool = raw
                .parse()
                .map_err(|_| format!("expected bool for {key}"))?;
            Ok(TuningValue::Bool(b))
        }
        TunableBounds::IntRange { .. } => {
            let v: i64 = raw
                .parse()
                .map_err(|_| format!("expected integer for {key}"))?;
            Ok(TuningValue::Int(v))
        }
        TunableBounds::UintRange { .. }
        | TunableBounds::PowerOfTwoRange { .. }
        | TunableBounds::MultipleOfRange { .. } => {
            let v: u64 = raw
                .parse()
                .map_err(|_| format!("expected unsigned integer for {key}"))?;
            Ok(TuningValue::Uint(v))
        }
        TunableBounds::FloatRange { .. } => {
            let v: f64 = raw
                .parse()
                .map_err(|_| format!("expected float for {key}"))?;
            Ok(TuningValue::Float(v))
        }
        TunableBounds::Enum { .. } | TunableBounds::FreeString => {
            Ok(TuningValue::String(raw.to_owned()))
        }
        TunableBounds::StringList => {
            let list = raw
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .collect();
            Ok(TuningValue::StringList(list))
        }
    }
}

fn cmd_set(args: &[String]) -> Result<(), String> {
    let mut positionals = Vec::new();
    let mut profile_path = None;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--profile" => profile_path = Some(PathBuf::from(next_arg(args, &mut i, "--profile")?)),
            s if s.starts_with('-') => return Err(format!("unknown autotune set option '{s}'")),
            s => positionals.push(s.to_owned()),
        }
        i += 1;
    }
    if positionals.len() != 2 {
        return Err("autotune set expects <key> <value>".into());
    }
    let key = &positionals[0];
    let val = parse_value_for_key(key, &positionals[1])?;
    let path = profile_path
        .or_else(default_profile_path)
        .ok_or("no tuning profile path configured")?;
    let mut profile = if path.is_file() {
        load_profile(&path).map_err(|e| e.to_string())?
    } else {
        TuningProfile::default()
    };
    profile.mode = "manual".to_owned();
    profile.config.set(key, val).map_err(|e| e.to_string())?;
    save_profile(&path, &profile).map_err(|e| e.to_string())?;
    println!("updated {key} in {}", path.display());
    Ok(())
}

fn cmd_reset(args: &[String]) -> Result<(), String> {
    let (explicit, _) = parse_optional_profile(args, "reset")?;
    reset_tuning();
    if let Some(path) = explicit.or_else(default_profile_path) {
        let profile = TuningProfile::default();
        save_profile(&path, &profile).map_err(|e| e.to_string())?;
        println!("reset {}", path.display());
    }
    Ok(())
}
