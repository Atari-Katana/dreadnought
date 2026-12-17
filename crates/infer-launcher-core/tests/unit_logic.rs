//! Unit tests for launcher args, auth/SHA-256, routing globs, atomic store, and artifact scanning.

use std::fs;
use std::net::IpAddr;
use std::time::{SystemTime, UNIX_EPOCH};

use infer_launcher_core::args::{
    command_line_for_display, context_length, find_flag, flag_value, ps_quote, remove_flag,
    render_launch_script_ps1, render_launch_script_sh, set_flag, strip_managed_flags,
};
use infer_launcher_core::artifact_scan::{inspect_infer_file, scan_artifact_dirs};
use infer_launcher_core::auth::{
    SessionStore, authenticate_key, create_api_key, is_loopback_peer, sha256_hex,
};
use infer_launcher_core::default_seed::seed_default_model_from_path;
use infer_launcher_core::hf_hub::builtin_catalog;
use infer_launcher_core::routing::{resolve_requested_model, wildcard_match};
use infer_launcher_core::state::{LauncherApp, LauncherOptions};
use infer_launcher_core::store::{DataDirLock, LauncherStore};
use infer_launcher_core::types::{
    ApiKeyScope, ArtifactEntry, ArtifactKind, ChatRecord, EnvVar, ModelConfig, ModelRoute,
    UnknownModelPolicy,
};

fn tmp_dir(tag: &str) -> std::path::PathBuf {
    let ns = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let d = std::env::temp_dir().join(format!("infer_lch_unit_{tag}_{ns}"));
    fs::create_dir_all(&d).unwrap();
    d
}

#[test]
fn args_and_script_rendering() {
    let mut args = vec![
        "--host".into(),
        "0.0.0.0".into(),
        "--port=8080".into(),
        "--max-context".into(),
        "4096".into(),
        "--kv-dtype".into(),
        "fp8".into(),
    ];
    assert!(find_flag(&args, "--port").is_some());
    assert_eq!(flag_value(&args, "--max-context").as_deref(), Some("4096"));
    assert_eq!(context_length(&args), 4096);

    let stripped = strip_managed_flags(&mut args);
    assert_eq!(stripped, vec!["--host", "--port"]);
    assert!(find_flag(&args, "--host").is_none());

    set_flag(&mut args, "--kv-dtype", "nvfp4");
    assert_eq!(flag_value(&args, "--kv-dtype").as_deref(), Some("nvfp4"));
    remove_flag(&mut args, "--max-context");
    assert_eq!(context_length(&args), 8192);

    let sh = render_launch_script_sh(
        "/opt/infer/infer-serve",
        "/models/qwen 3.5.infer",
        &args,
        &[EnvVar {
            name: "CUDA_VISIBLE_DEVICES".into(),
            value: "0".into(),
        }],
    );
    assert!(sh.contains("export CUDA_VISIBLE_DEVICES=0"));
    assert!(sh.contains("'/models/qwen 3.5.infer'"));
    assert!(command_line_for_display(&["a".into(), "b c".into()]).contains("'b c'"));

    let mut ps_args = args.clone();
    ps_args.push("@splat".into());
    let ps1 = render_launch_script_ps1(
        r"C:\Program Files\infer\infer-serve.exe",
        r"D:\models\qwen 3.5's.infer",
        &ps_args,
        &[
            EnvVar {
                name: "CUDA_VISIBLE_DEVICES".into(),
                value: "0'1".into(),
            },
            EnvVar {
                name: "BAD;INJECT".into(),
                value: "evil".into(),
            },
        ],
    );
    assert!(ps1.starts_with("$ErrorActionPreference = 'Stop'\n"));
    assert!(ps1.contains("$env:CUDA_VISIBLE_DEVICES = '0''1'"));
    assert!(!ps1.contains("BAD;INJECT"));
    assert!(ps1.contains(r"& 'C:\Program Files\infer\infer-serve.exe'"));
    assert!(ps1.contains(r"'D:\models\qwen 3.5''s.infer'"));
    assert!(ps1.contains("'@splat'"));
    assert_eq!(ps_quote("a'b"), "'a''b'");
    assert_eq!(ps_quote("@vars"), "'@vars'");
    assert_eq!(ps_quote("user@host"), "user@host");
}

#[test]
fn auth_keys_sessions_and_loopback() {
    let (mut rec, created) = create_api_key("dev-key".into(), ApiKeyScope::Admin, 1);
    assert!(created.key.starts_with("inx-"));
    assert_eq!(rec.sha256_hex, sha256_hex(created.key.as_bytes()));
    assert!(rec.last_used_at.is_none());

    let mut list = vec![rec.clone()];
    assert!(authenticate_key("wrong", &mut list).is_none());
    let matched = authenticate_key(&created.key, &mut list).unwrap();
    assert_eq!(matched.id, rec.id);
    assert!(matched.last_used_at.is_some());
    rec = matched.clone();
    assert_eq!(rec.scope, ApiKeyScope::Admin);

    let ss = SessionStore::default();
    let tok = ss.issue(&rec.id);
    assert!(ss.validate(&tok));
    ss.revoke(&tok);
    assert!(!ss.validate(&tok));

    assert!(is_loopback_peer(Some(
        "127.0.0.1".parse::<IpAddr>().unwrap()
    )));
    assert!(!is_loopback_peer(Some(
        "10.0.0.5".parse::<IpAddr>().unwrap()
    )));
}

#[test]
fn routing_globs_and_policies() {
    assert!(wildcard_match(
        "claude-*haiku*",
        "claude-3-5-haiku-20241022"
    ));
    assert!(!wildcard_match("claude-*haiku*", "claude-3-7-sonnet"));

    let arts = vec![ArtifactEntry {
        key: "k1".into(),
        path: "/m/a.infer".into(),
        name: "qwen-9b".into(),
        size_bytes: 100,
        arch: None,
        family: "qwen3.5".into(),
        kind: ArtifactKind::Model,
        has_tokenizer: true,
        has_vision: false,
        vocab_size: Some(32),
        max_position_embeddings: Some(256),
    }];
    let cfgs = vec![
        ModelConfig {
            id: "k1".into(),
            artifact_key: "k1".into(),
            name: "qwen-9b".into(),
            alias: Some("fast-qwen".into()),
            args: vec![],
            env: vec![],
            updated_at: 1,
        },
        ModelConfig {
            id: "k1@deadbeef".into(),
            artifact_key: "k1".into(),
            name: "qwen-9b-thinking".into(),
            alias: None,
            args: vec![],
            env: vec![],
            updated_at: 2,
        },
    ];
    let routes = vec![ModelRoute {
        pattern: "*haiku*".into(),
        target: "loaded".into(),
    }];

    // Pin loaded overrides explicit request.
    let res = resolve_requested_model(
        Some("fast-qwen"),
        Some("k1@deadbeef"),
        true,
        &routes,
        UnknownModelPolicy::Reject,
        None,
        &cfgs,
        &arts,
    )
    .unwrap();
    assert_eq!(res.config_id, "k1@deadbeef");

    // Glob route resolves `*haiku*` -> `loaded`.
    let res = resolve_requested_model(
        Some("claude-haiku-test"),
        Some("k1@deadbeef"),
        false,
        &routes,
        UnknownModelPolicy::Reject,
        None,
        &cfgs,
        &arts,
    )
    .unwrap();
    assert_eq!(res.config_id, "k1@deadbeef");

    // Alias lookup works.
    let res = resolve_requested_model(
        Some("fast-qwen"),
        None,
        false,
        &routes,
        UnknownModelPolicy::Reject,
        None,
        &cfgs,
        &arts,
    )
    .unwrap();
    assert_eq!(res.config_id, "k1");

    // Reject vs Loaded fallback for unknown model.
    assert!(
        resolve_requested_model(
            Some("unknown"),
            Some("k1"),
            false,
            &[],
            UnknownModelPolicy::Reject,
            None,
            &cfgs,
            &arts,
        )
        .is_none()
    );
    assert_eq!(
        resolve_requested_model(
            Some("unknown"),
            Some("k1"),
            false,
            &[],
            UnknownModelPolicy::Loaded,
            None,
            &cfgs,
            &arts,
        )
        .unwrap()
        .config_id,
        "k1"
    );
}

#[test]
fn store_persistence_lock_and_artifact_scanner() {
    let dir = tmp_dir("store");
    let _lock = DataDirLock::acquire(&dir).unwrap();
    let mut store = LauncherStore::open(dir.clone()).unwrap();
    store.record_usage("qwen-9b", 12, 34);
    store.append_event("test", "hello event");
    store
        .save_chat(ChatRecord {
            id: "c1".into(),
            title: "First".into(),
            model: Some("k1".into()),
            updated_at: 100,
            messages: vec![serde_json::json!({"role":"user","content":"hi"})],
        })
        .unwrap();
    assert_eq!(store.list_chats().unwrap().len(), 1);
    drop(store);

    let reopened = LauncherStore::open(dir.clone()).unwrap();
    assert_eq!(reopened.usage.total_completion_tokens, 34);
    assert_eq!(reopened.events.len(), 1);
    assert_eq!(reopened.get_chat("c1").unwrap().title, "First");

    // Scan synthetic auxiliary files (ngram, sidecar, secondary shard skipped, PEFT adapter).
    let scan_dir = dir.join("scan");
    fs::create_dir_all(scan_dir.join("my_lora")).unwrap();
    fs::write(scan_dir.join("my_lora/adapter_config.json"), "{}").unwrap();
    fs::write(scan_dir.join("my_lora/adapter_model.safetensors"), b"stub").unwrap();
    fs::write(scan_dir.join("wiki.ngram"), b"NG").unwrap();
    fs::write(scan_dir.join("sidecar.safetensors"), b"SC").unwrap();
    fs::write(scan_dir.join("m-00002-of-00002.infer"), b"shard2").unwrap();
    fs::write(scan_dir.join("m2-00002-of-00002.infernix"), b"shard2").unwrap();

    let (arts, warnings) = scan_artifact_dirs(&[scan_dir.to_string_lossy().into_owned()], 3);
    assert!(warnings.is_empty());
    assert!(arts.iter().any(|a| a.kind == ArtifactKind::Adapter));
    assert!(arts.iter().any(|a| a.kind == ArtifactKind::Ngram));
    assert!(arts.iter().any(|a| a.kind == ArtifactKind::Sidecar));
    assert!(!arts.iter().any(|a| a.path.contains("00002-of-00002")));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn qwen36_default_catalog_family_and_first_run_seeding() {
    use infer_artifact::writer::{ArtifactWriteOptions, ArtifactWriter, ObjectWriteSpec};
    use infer_core::weight::{QType, QuantLayout};
    use serde_json::{Map, json};

    let cat = builtin_catalog();
    assert_eq!(cat[0].id, "qwen3.5-9b");
    assert_eq!(cat[0].repo, "Qwen/Qwen3.5-9B");

    let dir = tmp_dir("q35_9b_seed");
    let models_dir = dir.join("models");
    let data_dir = dir.join("data");
    fs::create_dir_all(&models_dir).unwrap();
    let art_path = models_dir.join("Qwen3.5-9B-nvfp4.infer");

    let mut components = Map::new();
    components.insert(
        "text".into(),
        json!({
            "config": {
                "architectures": ["Qwen3_5ForCausalLM"],
                "model_type": "qwen3_5_text",
                "vocab_size": 32,
                "max_position_embeddings": 4096
            }
        }),
    );
    let mut bindings = Map::new();
    bindings.insert(
        "text/token_embedding".into(),
        json!({ "object": "text/token_embedding" }),
    );
    let specs = vec![ObjectWriteSpec::Tensor {
        id: "text/token_embedding".into(),
        shape: vec![4, 4],
        format: QType::Bf16,
        layout: QuantLayout::Contiguous,
    }];
    let mut w = ArtifactWriter::create(
        &art_path,
        &specs,
        ArtifactWriteOptions {
            components: components.clone(),
            bindings: bindings.clone(),
            ..ArtifactWriteOptions::default()
        },
    )
    .unwrap();
    w.write_object("text/token_embedding", &[0u8; 32]).unwrap();
    w.finish().unwrap();

    let legacy_path = models_dir.join("legacy-qwen3.5.infernix");
    let mut legacy_w = ArtifactWriter::create(
        &legacy_path,
        &specs,
        ArtifactWriteOptions {
            components,
            bindings,
            ..ArtifactWriteOptions::default()
        },
    )
    .unwrap();
    legacy_w
        .write_object("text/token_embedding", &[0u8; 32])
        .unwrap();
    legacy_w.finish().unwrap();

    let scanned = inspect_infer_file(&art_path).unwrap();
    assert_eq!(scanned.family, "qwen3.5");
    let (both_arts, _) = scan_artifact_dirs(&[models_dir.to_string_lossy().into_owned()], 2);
    assert!(both_arts.iter().any(|a| a.path.ends_with(".infer")));
    assert!(both_arts.iter().any(|a| a.path.ends_with(".infernix")));

    let app = LauncherApp::open(
        LauncherOptions {
            data_dir: data_dir.clone(),
            host: Some("127.0.0.1".into()),
            port: Some(0),
            serve_executable: None,
            ui_dir: None,
            ablate_tool: None,
            open_browser: false,
            version: "0.1.0-test".into(),
        },
        None,
    )
    .unwrap();
    assert!(seed_default_model_from_path(&app, &art_path));
    // Re-seeding once configured is a no-op.
    assert!(!seed_default_model_from_path(&app, &art_path));

    let st = app.store.lock().unwrap();
    assert_eq!(
        st.config.settings.default_model.as_deref(),
        Some("Qwen3.5-9B")
    );
    assert!(st.config.settings.autoload);
    assert_eq!(st.config.settings.model_dirs.len(), 1);
    let seeded = st
        .config
        .model_configs
        .iter()
        .find(|c| c.artifact_key == scanned.key)
        .expect("seeded Qwen3.5-9B config");
    assert_eq!(seeded.alias.as_deref(), Some("Qwen3.5-9B"));
    assert!(seeded.args.contains(&"--kv-dtype".to_owned()));
    drop(st);

    let _ = fs::remove_dir_all(&dir);
}
