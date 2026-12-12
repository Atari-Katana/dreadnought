//! Integration test for `/launcher/api/tuning` GET, PUT, validation rejection, and POST reset.

use std::fs;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use infernix_core::tuning::reset_tuning;
use infernix_launcher_core::server::build_launcher_router;
use infernix_launcher_core::state::{LauncherApp, LauncherOptions};
use serde_json::{Value, json};
use tokio::net::TcpListener;

struct ResetGuard;
impl Drop for ResetGuard {
    fn drop(&mut self) {
        reset_tuning();
    }
}

struct TempDir(PathBuf);
impl TempDir {
    fn new() -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let p = std::env::temp_dir().join(format!(
            "infernix_launcher_tuning_{}_{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&p).expect("create temp dir");
        Self(p)
    }
}
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[tokio::test]
async fn launcher_tuning_api_get_put_validate_and_reset() {
    let _guard = ResetGuard;
    let tmp = TempDir::new();
    let app = LauncherApp::open(
        LauncherOptions {
            data_dir: tmp.0.clone(),
            host: Some("127.0.0.1".to_owned()),
            port: Some(0),
            serve_executable: None,
            ui_dir: None,
            ablate_tool: None,
            open_browser: false,
            version: "0.1.0-test".to_owned(),
        },
        None,
    )
    .expect("open LauncherApp");

    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("local addr");
    let router = build_launcher_router(Arc::clone(&app));
    let server = tokio::spawn(async move {
        let _ = axum::serve(
            listener,
            router.into_make_service_with_connect_info::<SocketAddr>(),
        )
        .await;
    });

    let client = reqwest::Client::new();
    let base = format!("http://{addr}/launcher/api/tuning");

    // 1. GET returns all 197 descriptors and active config.
    let get_resp: Value = client
        .get(&base)
        .send()
        .await
        .expect("GET tuning")
        .error_for_status()
        .expect("200 OK")
        .json()
        .await
        .expect("json");
    assert_eq!(get_resp["descriptors"].as_array().map(Vec::len), Some(197));

    // 2. PUT valid update (persist: false so host files are untouched).
    let put_resp: Value = client
        .put(&base)
        .json(&json!({
            "set": {
                "ops.tiled_min_m": { "type": "uint", "value": 4 }
            },
            "persist": false
        }))
        .send()
        .await
        .expect("PUT tuning")
        .error_for_status()
        .expect("200 OK")
        .json()
        .await
        .expect("json");
    assert_eq!(put_resp["ok"], json!(true));
    assert_eq!(put_resp["config"]["ops"]["tiled_min_m"], json!(4));

    // 3. PUT invalid value must be rejected with 4xx.
    let bad = client
        .put(&base)
        .json(&json!({
            "set": {
                "ops.bf16_tc_bm": { "type": "uint", "value": 17 }
            },
            "persist": false
        }))
        .send()
        .await
        .expect("PUT invalid");
    assert!(bad.status().is_client_error());

    // 4. POST reset restores compiled default.
    let rst_resp: Value = client
        .post(format!("{base}/reset"))
        .send()
        .await
        .expect("POST reset")
        .error_for_status()
        .expect("200 OK")
        .json()
        .await
        .expect("json");
    assert_eq!(rst_resp["ok"], json!(true));
    assert_eq!(rst_resp["config"]["ops"]["tiled_min_m"], json!(8));

    // 5. Corrupt saved profile must surface saved_profile_error on GET and fail PUT with persist=true.
    let corrupt_path = std::env::temp_dir().join(format!(
        "infernix_corrupt_tuning_{}.json",
        std::process::id()
    ));
    std::fs::write(&corrupt_path, b"{not valid json").unwrap();
    let prev_env = std::env::var_os("INFERNIX_TUNING_PROFILE");
    unsafe { std::env::set_var("INFERNIX_TUNING_PROFILE", &corrupt_path) };

    let err_get: Value = client
        .get(&base)
        .send()
        .await
        .expect("GET tuning with corrupt profile")
        .error_for_status()
        .expect("200 OK")
        .json()
        .await
        .expect("json");
    assert!(err_get["saved_profile"].is_null());
    assert!(
        err_get["saved_profile_error"]
            .as_str()
            .is_some_and(|s| !s.is_empty()),
        "expected saved_profile_error, got: {err_get}"
    );

    let err_put = client
        .put(&base)
        .json(&json!({
            "set": { "ops.tiled_min_m": { "type": "uint", "value": 4 } },
            "persist": true
        }))
        .send()
        .await
        .expect("PUT persist over corrupt profile");
    assert!(err_put.status().is_server_error());

    match prev_env {
        Some(v) => unsafe { std::env::set_var("INFERNIX_TUNING_PROFILE", v) },
        None => unsafe { std::env::remove_var("INFERNIX_TUNING_PROFILE") },
    }
    let _ = std::fs::remove_file(&corrupt_path);

    server.abort();
}
