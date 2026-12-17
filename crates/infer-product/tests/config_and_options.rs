//! Integration tests for TOML config precedence, secret redaction, CLI/Serve parsers, and formatting.

use std::fs;
use std::time::{SystemTime, UNIX_EPOCH};

use infer_core::kv_format::KvCacheStorage;
use infer_product::cli_options::parse_cli_options;
use infer_product::config_file::{describe_config, redact_option_values};
use infer_product::default_model::{
    DEFAULT_MODEL_FILENAME, DEFAULT_MODEL_LEGACY_FILENAME, DEFAULT_MODEL_SUBDIR,
    resolve_default_model_path_with,
};
use infer_product::logging::{
    colourize, format_pretty_bytes, format_pretty_duration, format_pretty_percent,
    format_pretty_rate,
};
use infer_product::serve_options::{ServeOptions, parse_serve_options};
use infer_runtime::types::{KvCapacityMode, LogitsDtype};

#[test]
fn toml_config_table_scoping_and_cli_override_precedence() {
    let ns = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("infer_prod_{ns}"));
    fs::create_dir_all(&dir).unwrap();
    let cfg = dir.join("config.toml");
    fs::write(
        &cfg,
        r#"
model = "/models/default.infer"
kv_dtype = "fp8"
fast_path = ["prompt-pv8", "batched-decode"]

[cli]
max_new = 256
greedy = true

[serve]
port = 9090
max_concurrency = 4
api_key = "secret-key"
"#,
    )
    .unwrap();

    // CLI parses [cli], skips [serve], and overrides --max-new cleanly.
    let cli_args = vec![
        "infer".into(),
        "--config".into(),
        cfg.to_string_lossy().into_owned(),
        "--max-new".into(),
        "64".into(),
        "--logits-dtype".into(),
        "bf16".into(),
    ];
    let cli = parse_cli_options(&cli_args).unwrap();
    assert_eq!(
        cli.artifact_path.to_string_lossy(),
        "/models/default.infer"
    );
    assert_eq!(cli.max_new, 64);
    assert!(cli.greedy);
    assert_eq!(cli.kv_cache, KvCacheStorage::Fp8E4M3Row256);
    assert_eq!(cli.logits_dtype, LogitsDtype::Bf16);
    assert_eq!(cli.fast_paths.len(), 2);

    // Serve parses [serve], skips [cli], and supports --kv-capacity auto & positional model override.
    let serve_args = vec![
        "infer-serve".into(),
        "/models/override.infer".into(),
        "--config".into(),
        cfg.to_string_lossy().into_owned(),
        "--kv-capacity".into(),
        "auto".into(),
    ];
    let srv = parse_serve_options(&serve_args).unwrap();
    assert_eq!(
        srv.artifact_path.to_string_lossy(),
        "/models/override.infer"
    );
    assert_eq!(srv.port, 9090);
    assert_eq!(srv.max_concurrency, 4);
    assert_eq!(srv.api_key, "secret-key");
    assert_eq!(srv.kv_capacity.mode, KvCapacityMode::Automatic);

    // Redaction & describe_config formatting.
    let redacted = redact_option_values(srv.config_arguments.clone(), &["--api-key"]);
    let desc = describe_config("config.toml", &redacted);
    assert!(desc.contains("<redacted>"));
    assert!(!desc.contains("secret-key"));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn serve_options_default_port_is_1337() {
    assert_eq!(ServeOptions::default().port, 1337);

    let default_parsed =
        parse_serve_options(&["infer-serve".into(), "/models/m.infer".into()]).unwrap();
    assert_eq!(default_parsed.port, 1337);

    let override_parsed = parse_serve_options(&[
        "infer-serve".into(),
        "/models/m.infer".into(),
        "--port".into(),
        "9090".into(),
    ])
    .unwrap();
    assert_eq!(override_parsed.port, 9090);
}

#[test]
fn pretty_formatters_and_ansi_colors() {
    assert_eq!(format_pretty_bytes(512), "512 B");
    assert_eq!(format_pretty_bytes(2 << 20), "2.00 MiB");
    assert_eq!(format_pretty_bytes(3 << 30), "3.00 GiB");
    assert_eq!(format_pretty_duration(0.025), "25.0 ms");
    assert_eq!(format_pretty_duration(2.5), "2.50 s");
    assert_eq!(format_pretty_rate(123.45, "tok"), "123.5 tok/s");
    assert_eq!(format_pretty_percent(0.875), "87.5%");
    assert_eq!(colourize("ok", "status", false), "ok");
    assert!(colourize("ok", "status", true).starts_with("\x1b[38;5;"));
}

#[test]
fn default_model_resolution_precedence_and_omitted_arg_fallback() {
    let ns = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("infer_def_{ns}"));
    let cwd = dir.join("ws");
    let exe_parent = dir.join("binroot");
    let home = dir.join("home");
    fs::create_dir_all(cwd.join("models")).unwrap();
    fs::create_dir_all(exe_parent.join("target/release")).unwrap();
    fs::create_dir_all(exe_parent.join("models")).unwrap();
    fs::create_dir_all(home.join(".infer-launcher/models")).unwrap();

    let cwd_model = cwd.join("models").join(DEFAULT_MODEL_FILENAME);
    let exe_model = exe_parent.join("models").join(DEFAULT_MODEL_FILENAME);
    let home_nested_dir = home.join("models").join(DEFAULT_MODEL_SUBDIR);
    let home_models_file = home_nested_dir.join(DEFAULT_MODEL_FILENAME);
    let home_legacy_file = home_nested_dir.join(DEFAULT_MODEL_LEGACY_FILENAME);
    let launcher_model = home
        .join(".infer-launcher/models")
        .join(DEFAULT_MODEL_FILENAME);
    let exe_bin = exe_parent.join("target/release/infer");
    fs::create_dir_all(&home_nested_dir).unwrap();
    fs::write(&launcher_model, b"launcher").unwrap();

    // Disable with "none" or empty env override.
    assert_eq!(
        resolve_default_model_path_with(Some("none"), Some(&cwd), Some(&exe_bin), Some(&home)),
        None
    );
    assert_eq!(
        resolve_default_model_path_with(Some("  "), Some(&cwd), Some(&exe_bin), Some(&home)),
        None
    );
    // Explicit env path wins.
    assert_eq!(
        resolve_default_model_path_with(
            Some("/tmp/custom.infer"),
            Some(&cwd),
            Some(&exe_bin),
            Some(&home)
        ),
        Some("/tmp/custom.infer".into())
    );
    // Fallback chain: ~/.infer-launcher/models -> ~/models (legacy .infernix fallback, .infer preferred) -> exe ancestor -> cwd.
    assert_eq!(
        resolve_default_model_path_with(None, Some(&cwd), Some(&exe_bin), Some(&home)),
        Some(launcher_model)
    );
    fs::write(&home_legacy_file, b"home_legacy").unwrap();
    assert_eq!(
        resolve_default_model_path_with(None, Some(&cwd), Some(&exe_bin), Some(&home)),
        Some(home_legacy_file)
    );
    fs::write(&home_models_file, b"home_models").unwrap();
    assert_eq!(
        resolve_default_model_path_with(None, Some(&cwd), Some(&exe_bin), Some(&home)),
        Some(home_models_file)
    );
    fs::write(&exe_model, b"exe").unwrap();
    assert_eq!(
        resolve_default_model_path_with(None, Some(&cwd), Some(&exe_bin), Some(&home)),
        Some(exe_model)
    );
    fs::write(&cwd_model, b"cwd").unwrap();
    assert_eq!(
        resolve_default_model_path_with(None, Some(&cwd), Some(&exe_bin), Some(&home)),
        Some(cwd_model)
    );

    let _ = fs::remove_dir_all(&dir);
}
