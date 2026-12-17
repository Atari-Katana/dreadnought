//! Launch argument vector helpers, managed flag stripping, and shell script rendering.

use crate::types::EnvVar;

pub const MANAGED_FLAGS: &[&str] = &[
    "--host",
    "--port",
    "--api-key",
    "--model-id",
    "--config",
    "--log-colours",
];

pub fn find_flag(args: &[String], flag: &str) -> Option<usize> {
    let prefix = format!("{flag}=");
    args.iter()
        .position(|a| a == flag || a.starts_with(&prefix))
}

pub fn flag_value(args: &[String], flag: &str) -> Option<String> {
    let prefix = format!("{flag}=");
    let mut found = None;
    let mut i = 0usize;
    while i < args.len() {
        let a = &args[i];
        if a == flag {
            if let Some(next) = args.get(i + 1)
                && !next.starts_with("--")
            {
                found = Some(next.clone());
                i += 2;
                continue;
            }
        } else if let Some(rest) = a.strip_prefix(&prefix) {
            found = Some(rest.to_owned());
        }
        i += 1;
    }
    found
}

pub fn set_flag(args: &mut Vec<String>, flag: &str, value: &str) {
    remove_flag(args, flag);
    args.push(flag.to_owned());
    args.push(value.to_owned());
}

pub fn remove_flag(args: &mut Vec<String>, flag: &str) {
    let prefix = format!("{flag}=");
    let mut kept = Vec::with_capacity(args.len());
    let mut i = 0usize;
    while i < args.len() {
        let a = &args[i];
        if a == flag {
            i += 1;
            if let Some(next) = args.get(i)
                && !next.starts_with("--")
            {
                i += 1;
            }
            continue;
        }
        if a.starts_with(&prefix) {
            i += 1;
            continue;
        }
        kept.push(a.clone());
        i += 1;
    }
    *args = kept;
}

pub fn strip_managed_flags(args: &mut Vec<String>) -> Vec<String> {
    let mut removed = Vec::new();
    for &f in MANAGED_FLAGS {
        if find_flag(args, f).is_some() {
            remove_flag(args, f);
            removed.push(f.to_owned());
        }
    }
    removed
}

pub fn context_length(args: &[String]) -> u64 {
    match flag_value(args, "--max-context").as_deref() {
        Some("auto") => 0,
        Some(v) => v.parse::<u64>().unwrap_or(8192),
        None => 8192,
    }
}

pub fn shell_quote(arg: &str) -> String {
    if !arg.is_empty()
        && arg
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"-_./:=@".contains(&b))
    {
        return arg.to_owned();
    }
    let escaped = arg.replace('\'', "'\"'\"'");
    format!("'{escaped}'")
}

pub fn command_line_for_display(argv: &[String]) -> String {
    argv.iter()
        .map(|a| shell_quote(a))
        .collect::<Vec<_>>()
        .join(" ")
}

pub fn is_valid_env_name(name: &str) -> bool {
    let bytes = name.as_bytes();
    !bytes.is_empty()
        && (bytes[0].is_ascii_alphabetic() || bytes[0] == b'_')
        && bytes[1..]
            .iter()
            .all(|b| b.is_ascii_alphanumeric() || *b == b'_')
}

pub fn ps_quote(arg: &str) -> String {
    if !arg.is_empty()
        && !arg.starts_with('@')
        && arg
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"-_./:=@".contains(&b))
    {
        return arg.to_owned();
    }
    let escaped = arg.replace('\'', "''");
    format!("'{escaped}'")
}

pub fn render_launch_script_sh(
    serve_exe: &str,
    artifact_path: &str,
    args: &[String],
    env: &[EnvVar],
) -> String {
    let mut out = String::from("#!/usr/bin/env bash\nset -euo pipefail\n");
    for e in env {
        if is_valid_env_name(&e.name) {
            out.push_str(&format!("export {}={}\n", e.name, shell_quote(&e.value)));
        }
    }
    let mut cmd = vec![serve_exe.to_owned(), artifact_path.to_owned()];
    cmd.extend_from_slice(args);
    out.push_str("exec ");
    out.push_str(&command_line_for_display(&cmd));
    out.push('\n');
    out
}

pub fn render_launch_script_ps1(
    serve_exe: &str,
    artifact_path: &str,
    args: &[String],
    env: &[EnvVar],
) -> String {
    let mut out = String::from("$ErrorActionPreference = 'Stop'\n");
    for e in env {
        if is_valid_env_name(&e.name) {
            let val = e.value.replace('\'', "''");
            out.push_str(&format!("$env:{} = '{}'\n", e.name, val));
        }
    }
    let mut cmd = vec![serve_exe.to_owned(), artifact_path.to_owned()];
    cmd.extend_from_slice(args);
    let rendered: Vec<String> = cmd.iter().map(|a| ps_quote(a)).collect();
    out.push_str("& ");
    out.push_str(&rendered.join(" "));
    out.push('\n');
    out
}
