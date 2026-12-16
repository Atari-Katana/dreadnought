//! Tests for Activation Beacon and Sink/Register KV eviction CLI and TOML options.

use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};
use std::{env, fs};

use infernix_product::cli_options::parse_cli_options;
use infernix_product::serve_options::{parse_serve_options, serve_usage_text};

#[test]
fn serve_and_cli_beacon_flags_and_toml_roundtrip() {
    let ns = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
    let dir = env::temp_dir().join(format!("infernix_prod_beacon_{ns}"));
    fs::create_dir_all(&dir).unwrap();
    let model = dir.join("m.infernix");
    fs::write(&model, b"").unwrap();
    let cfg = dir.join("cfg.toml");
    fs::write(
        &cfg,
        "[serve]\nbeacon-interval = 512\nbeacon-ratio = 8\nkv-sink-tokens = 4\nkv-window-tokens = 64\n",
    )
    .unwrap();

    let s = parse_serve_options(&[
        "infernix-serve".into(),
        model.to_string_lossy().into_owned(),
        "--config".into(),
        cfg.to_string_lossy().into_owned(),
        "--beacon-adapter".into(),
        "/tmp/beacon.safetensors".into(),
    ])
    .unwrap();
    assert_eq!(s.beacon.adapter_path, Some(PathBuf::from("/tmp/beacon.safetensors")));
    assert_eq!(s.beacon.interval, 512);
    assert_eq!(s.beacon.ratio, 8);
    assert_eq!(s.beacon.kv_sink_tokens, 4);
    assert_eq!(s.beacon.kv_window_tokens, 64);

    let eo = s.to_engine_options();
    assert_eq!(eo.beacon, s.beacon);
    assert!(serve_usage_text("infernix-serve").contains("--beacon-adapter"));

    let c = parse_cli_options(&[
        "infernix".into(),
        model.to_string_lossy().into_owned(),
        "--beacon-ratio".into(),
        "4".into(),
        "--kv-sink-tokens".into(),
        "2".into(),
        "--kv-window-tokens".into(),
        "32".into(),
    ])
    .unwrap();
    assert_eq!(c.beacon.ratio, 4);
    assert_eq!(c.beacon.kv_sink_tokens, 2);
    assert_eq!(c.beacon.kv_window_tokens, 32);

    let err = parse_serve_options(&[
        "infernix-serve".into(),
        model.to_string_lossy().into_owned(),
        "--beacon-ratio".into(),
        "1".into(),
    ])
    .unwrap_err();
    assert!(err.to_string().contains("--beacon-ratio"));
    let _ = fs::remove_dir_all(&dir);
}
