mod fixtures;

use std::fs;
use std::sync::Arc;

use fixtures::{find_infernix_serve_bin, unique_tmp, write_q35_artifact};
use infernix_launcher_core::server::BoundLauncherServer;
use infernix_launcher_core::state::{LauncherApp, LauncherOptions};
use serde_json::{Value, json};
use tokio::sync::oneshot;

const EMBEDDED_INDEX_HTML: &str = include_str!("../../assets/index.html");

fn has_cuda_gpu() -> bool {
    infernix_core::cuda::device_count().is_ok_and(|n| n > 0)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn launcher_supervises_child_serve_and_proxies_end_to_end() {
    if !has_cuda_gpu() {
        eprintln!("skipping launcher e2e: no CUDA GPU available");
        return;
    }
    let Some(serve_bin) = find_infernix_serve_bin() else {
        eprintln!("skipping launcher e2e: build `infernix-serve` binary first");
        return;
    };

    let tmp = unique_tmp("srv");
    let data_dir = tmp.join("data");
    let models_dir = tmp.join("models");
    fs::create_dir_all(&data_dir).unwrap();
    fs::create_dir_all(&models_dir).unwrap();
    let model_path = models_dir.join("qwen3.5-test.infernix");
    write_q35_artifact(&model_path);

    let app = LauncherApp::open(
        LauncherOptions {
            data_dir: data_dir.clone(),
            host: Some("127.0.0.1".into()),
            port: Some(0),
            serve_executable: Some(serve_bin),
            ui_dir: None,
            ablate_tool: None,
            open_browser: false,
            version: "0.1.0-test".into(),
        },
        Some(EMBEDDED_INDEX_HTML.to_owned()),
    )
    .unwrap();

    let srv = BoundLauncherServer::bind(Arc::clone(&app)).await.unwrap();
    let base = format!("http://{}", srv.local_addr());
    let (tx, rx) = oneshot::channel::<()>();
    let srv_task = tokio::spawn(async move {
        srv.serve_until(async {
            let _ = rx.await;
        })
        .await
        .unwrap();
    });

    let client = reqwest::Client::new();

    // 1. Embedded WebUI served on `/`
    let ui_html = client
        .get(format!("{base}/"))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(ui_html.contains("<title>Infernix Launcher</title>"));

    // 2. Register model dir & verify discovery of Qwen3_5ForCausalLM
    let lib: Value = client
        .post(format!("{base}/launcher/api/dirs"))
        .json(&json!({ "path": models_dir.to_string_lossy() }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(lib["artifacts"][0]["arch"], "Qwen3_5ForCausalLM");
    let cfg_id = lib["configs"][0]["id"].as_str().unwrap().to_owned();

    // 3. Configure --kv-capacity 256 --max-context 256, run --plan, inspect script
    let saved: Value = client
        .put(format!("{base}/launcher/api/models/{cfg_id}/config"))
        .json(&json!({
            "name": "q35-e2e",
            "alias": "q35-alias",
            "args": ["--kv-capacity", "256", "--max-context", "256"]
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(saved["alias"], "q35-alias");

    let plan: Value = client
        .post(format!("{base}/launcher/api/models/{cfg_id}/plan"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(plan["fits"], true);

    let script: Value = client
        .get(format!("{base}/launcher/api/models/{cfg_id}/script"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(script["sh"].as_str().unwrap().contains("--kv-capacity 256"));

    // 4. Spawn REAL infernix-serve child via /launcher/api/models/{id}/load
    let inst: Value = client
        .post(format!("{base}/launcher/api/models/{cfg_id}/load"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(inst["status"], "ready", "unexpected /load response: {inst}");
    assert!(inst["pid"].as_u64().unwrap() > 0);

    // 5. Proxy /v1/chat/completions (sync + SSE) and /v1/messages through launcher -> child serve
    let chat_res: Value = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({
            "model": "q35-alias",
            "messages": [{"role": "user", "content": "hi"}],
            "max_completion_tokens": 3,
            "temperature": 0.0
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(chat_res["usage"]["completion_tokens"], 3);

    let sse_text = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({
            "model": "q35-alias",
            "messages": [{"role": "user", "content": "hi"}],
            "max_completion_tokens": 2,
            "temperature": 0.0,
            "stream": true
        }))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(sse_text.contains("chat.completion.chunk"));
    assert!(sse_text.contains("data: [DONE]"));

    let anth: Value = client
        .post(format!("{base}/v1/messages"))
        .json(&json!({
            "model": "q35-alias",
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 2,
            "temperature": 0.0
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(anth["type"], "message");

    // 6. Verify persistent token usage incremented cleanly
    let usage: Value = client
        .get(format!("{base}/launcher/api/usage"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(usage["total_completion_tokens"].as_u64().unwrap() >= 7);

    // 7. Create API key -> verify /v1/models 401 without key & 200 with key -> delete key
    let created_key: Value = client
        .post(format!("{base}/launcher/api/keys"))
        .json(&json!({ "name": "ci-key", "scope": "api" }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let secret = created_key["key"].as_str().unwrap().to_owned();
    let key_id = created_key["id"].as_str().unwrap().to_owned();

    let unauth = client
        .get(format!("{base}/v1/models"))
        .send()
        .await
        .unwrap();
    assert_eq!(unauth.status().as_u16(), 401);

    let authed = client
        .get(format!("{base}/v1/models"))
        .bearer_auth(&secret)
        .send()
        .await
        .unwrap();
    assert_eq!(authed.status().as_u16(), 200);

    client
        .delete(format!("{base}/launcher/api/keys/{key_id}"))
        .send()
        .await
        .unwrap();

    // 8. Verify telemetry, chats, logs, events, and clean child unload
    let tel: Value = client
        .get(format!("{base}/launcher/api/telemetry"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(tel["samples"][0]["vram_total_bytes"].as_u64().unwrap() > 0);
    assert!(tel["samples"][0]["ram_total_bytes"].as_u64().unwrap() > 0);

    // Chats HTTP CRUD
    let put_chat = client
        .put(format!("{base}/launcher/api/chats/e2e-chat"))
        .json(&json!({
            "id": "e2e-chat",
            "title": "Launcher E2E",
            "model": cfg_id,
            "updated_at": 12345,
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(put_chat.status().as_u16(), 200);
    let chat_list: Value = client
        .get(format!("{base}/launcher/api/chats"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(chat_list["chats"].as_array().unwrap().len(), 1);
    let del_chat = client
        .delete(format!("{base}/launcher/api/chats/e2e-chat"))
        .send()
        .await
        .unwrap();
    assert_eq!(del_chat.status().as_u16(), 200);

    let logs: Value = client
        .get(format!("{base}/launcher/api/logs"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(!logs["lines"].as_array().unwrap().is_empty());

    let evs: Value = client
        .get(format!("{base}/launcher/api/eventlog"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(!evs["entries"].as_array().unwrap().is_empty());

    let unloaded: Value = client
        .post(format!("{base}/launcher/api/unload"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(unloaded["status"], "stopped");

    let _ = tx.send(());
    srv_task.await.unwrap();
    let _ = fs::remove_dir_all(&tmp);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn launcher_autoloads_default_model_on_startup() {
    if !has_cuda_gpu() {
        return;
    }
    let Some(serve_bin) = find_infernix_serve_bin() else {
        return;
    };

    let tmp = unique_tmp("autoload");
    let data_dir = tmp.join("data");
    let models_dir = tmp.join("models");
    fs::create_dir_all(&data_dir).unwrap();
    fs::create_dir_all(&models_dir).unwrap();
    let model_path = models_dir.join("Qwen3.6-27B-nvfp4.infernix");
    write_q35_artifact(&model_path);

    let app = LauncherApp::open(
        LauncherOptions {
            data_dir: data_dir.clone(),
            host: Some("127.0.0.1".into()),
            port: Some(0),
            serve_executable: Some(serve_bin),
            ui_dir: None,
            ablate_tool: None,
            open_browser: false,
            version: "0.1.0-test".into(),
        },
        Some(EMBEDDED_INDEX_HTML.to_owned()),
    )
    .unwrap();
    assert!(infernix_launcher_core::default_seed::seed_default_model_from_path(&app, &model_path));

    let srv = BoundLauncherServer::bind(Arc::clone(&app)).await.unwrap();
    let base = format!("http://{}", srv.local_addr());
    let (tx, rx) = oneshot::channel::<()>();
    let srv_task = tokio::spawn(async move {
        srv.serve_until(async {
            let _ = rx.await;
        })
        .await
        .unwrap();
    });

    let client = reqwest::Client::new();
    let mut ready = false;
    for _ in 0..80 {
        let inst: Value = client
            .get(format!("{base}/launcher/api/instance"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        if inst["status"] == "ready" {
            ready = true;
            assert_eq!(inst["model_name"], "Qwen3.6-27B-nvfp4");
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
    }
    assert!(ready, "startup autoload did not reach ready state");

    let _ = tx.send(());
    srv_task.await.unwrap();
    let _ = fs::remove_dir_all(&tmp);
}
