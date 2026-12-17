//! TOML `--config` parser, `[serve]`/`[cli]` table scoping, secret redaction,
//! and CLI-over-config argument merger (`src/product/config/config_file.cpp`).

use std::fs;

use crate::error::{ProductError, ProductResult};

#[derive(Debug, Clone, Copy)]
pub struct ConfigOption {
    pub name: &'static str,
    pub takes_value: bool,
    pub repeatable: bool,
}

pub struct ConfigProgram<'a> {
    pub table: &'a str,
    pub other_table: &'a str,
    pub find_option: &'a dyn Fn(&str) -> Option<&'static ConfigOption>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ConfigFile {
    pub model: Option<String>,
    pub arguments: Vec<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ProgramArguments {
    pub model: String,
    pub arguments: Vec<String>,
    pub config_path: Option<String>,
    pub config_arguments: Vec<String>,
}

/// Parses TOML config file scoped to `program.table` (skipping `program.other_table`).
pub fn read_config_file(path: &str, program: &ConfigProgram<'_>) -> ProductResult<ConfigFile> {
    let raw = fs::read_to_string(path)
        .map_err(|e| ProductError::Config(format!("cannot read config file '{path}': {e}")))?;
    let val: toml::Value = raw.parse().map_err(|e: toml::de::Error| {
        ProductError::Config(format!("failed to parse TOML '{path}': {e}"))
    })?;
    let root = val.as_table().ok_or_else(|| {
        ProductError::Config(format!("'{path}': top-level TOML value must be a table"))
    })?;

    let mut model = None;
    let mut top_args = Vec::new();
    let mut table_args = Vec::new();

    for (k, v) in root {
        if k == program.table {
            let sub = v.as_table().ok_or_else(|| {
                ProductError::Config(format!("'{path}': [{k}] must be a TOML table"))
            })?;
            for (sk, sv) in sub {
                if sk == "model" {
                    model = Some(expect_str(sv, path, sk)?);
                } else {
                    append_option(sk, sv, path, program, &mut table_args)?;
                }
            }
            continue;
        }
        if k == program.other_table {
            if !v.is_table() {
                return Err(ProductError::Config(format!(
                    "'{path}': [{k}] must be a TOML table"
                )));
            }
            continue;
        }
        if v.is_table() {
            return Err(ProductError::Config(format!(
                "'{path}': unknown TOML table [{k}]"
            )));
        }
        if k == "model" {
            if model.is_none() {
                model = Some(expect_str(v, path, k)?);
            }
        } else {
            append_option(k, v, path, program, &mut top_args)?;
        }
    }

    top_args.extend(table_args);
    Ok(ConfigFile {
        model,
        arguments: top_args,
    })
}

fn expect_str(v: &toml::Value, path: &str, key: &str) -> ProductResult<String> {
    v.as_str()
        .map(str::to_owned)
        .ok_or_else(|| ProductError::Config(format!("'{path}': key '{key}' must be a string")))
}

fn toml_scalar_to_arg(v: &toml::Value, path: &str, key: &str) -> ProductResult<String> {
    match v {
        toml::Value::String(s) => Ok(s.clone()),
        toml::Value::Integer(i) => Ok(i.to_string()),
        toml::Value::Float(f) => Ok(f.to_string()),
        toml::Value::Boolean(b) => Ok(if *b { "true" } else { "false" }.to_owned()),
        _ => Err(ProductError::Config(format!(
            "'{path}': key '{key}' has unsupported TOML type"
        ))),
    }
}

fn append_option(
    key: &str,
    val: &toml::Value,
    path: &str,
    program: &ConfigProgram<'_>,
    out: &mut Vec<String>,
) -> ProductResult<()> {
    if key == "config" {
        return Err(ProductError::Config(format!(
            "'{path}': 'config' key cannot be nested inside config file"
        )));
    }
    let opt_name = format!("--{}", key.replace('_', "-"));
    let opt = (program.find_option)(&opt_name).ok_or_else(|| {
        ProductError::Config(format!("'{path}': unknown config option '{opt_name}'"))
    })?;
    if let Some(arr) = val.as_array() {
        if !opt.repeatable {
            return Err(ProductError::Config(format!(
                "'{path}': option '{opt_name}' does not accept arrays"
            )));
        }
        for item in arr {
            if !opt.takes_value {
                return Err(ProductError::Config(format!(
                    "'{path}': flag '{opt_name}' cannot take an array"
                )));
            }
            out.push(opt.name.to_owned());
            out.push(toml_scalar_to_arg(item, path, key)?);
        }
        return Ok(());
    }
    if !opt.takes_value {
        let b = val.as_bool().ok_or_else(|| {
            ProductError::Config(format!("'{path}': flag '{opt_name}' requires a boolean"))
        })?;
        if b {
            out.push(opt.name.to_owned());
        }
        return Ok(());
    }
    out.push(opt.name.to_owned());
    out.push(toml_scalar_to_arg(val, path, key)?);
    Ok(())
}

/// Merges `--config FILE` arguments before CLI arguments so CLI flags override TOML settings.
pub fn read_program_arguments(
    raw_args: &[String],
    program: &ConfigProgram<'_>,
) -> ProductResult<ProgramArguments> {
    let mut cli_model: Option<String> = None;
    let mut cli_args = Vec::new();
    let mut config_path: Option<String> = None;

    let mut i = 1usize;
    while i < raw_args.len() {
        let arg = &raw_args[i];
        if i == 1 && !arg.starts_with('-') {
            cli_model = Some(arg.clone());
            i += 1;
            continue;
        }
        if arg == "--config" {
            if config_path.is_some() {
                return Err(ProductError::InvalidArgument(
                    "--config may only be specified once".into(),
                ));
            }
            i += 1;
            let p = raw_args.get(i).ok_or_else(|| {
                ProductError::InvalidArgument("--config requires a file path".into())
            })?;
            config_path = Some(p.clone());
            i += 1;
            continue;
        }
        cli_args.push(arg.clone());
        if let Some(opt) = (program.find_option)(arg)
            && opt.takes_value
        {
            i += 1;
            if let Some(val) = raw_args.get(i) {
                cli_args.push(val.clone());
            }
        }
        i += 1;
    }

    let mut config_args = Vec::new();
    let mut config_model = None;
    if let Some(cp) = &config_path {
        let parsed = read_config_file(cp, program)?;
        config_model = parsed.model;
        config_args = parsed.arguments;
    }

    let mut merged = config_args.clone();
    merged.extend(cli_args);
    Ok(ProgramArguments {
        model: cli_model.or(config_model).unwrap_or_default(),
        arguments: merged,
        config_path,
        config_arguments: config_args,
    })
}

pub fn describe_config(path: &str, arguments: &[String]) -> String {
    if arguments.is_empty() {
        return format!("config {path}: (no options)");
    }
    let formatted: Vec<String> = arguments
        .iter()
        .map(|a| {
            if a.contains(' ') {
                format!("\"{a}\"")
            } else {
                a.clone()
            }
        })
        .collect();
    format!("config {path}: {}", formatted.join(" "))
}

pub fn redact_option_values(mut arguments: Vec<String>, secrets: &[&str]) -> Vec<String> {
    let mut i = 0usize;
    while i + 1 < arguments.len() {
        if secrets.contains(&arguments[i].as_str()) {
            arguments[i + 1] = "<redacted>".into();
            i += 2;
        } else {
            i += 1;
        }
    }
    arguments
}
