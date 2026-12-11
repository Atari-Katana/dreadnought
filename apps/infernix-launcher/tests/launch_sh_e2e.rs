#![cfg(unix)]

#[path = "launcher_e2e/fixtures.rs"]
mod fixtures;

use std::fs;
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use fixtures::{unique_tmp, write_q35_artifact};
use serde_json::{Value, json};

fn has_cuda_gpu() -> bool {
    infernix_core::cuda::device_count().is_ok_and(|n| n > 0)
}

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn free_port() -> u16 {
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    l.local_addr().unwrap().port()
}

fn send_signal(pid: u32, sig: &str) {
    let _ = Command::new("kill")
        .args([sig, &pid.to_string()])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
}

fn pid_alive(pid: u32) -> bool {
    Command::new("kill")
        .args(["-0", &pid.to_string()])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

struct ChildGuard(Option<Child>);

impl ChildGuard {
    fn pid(&self) -> u32 {
        self.0.as_ref().unwrap().id()
    }
    fn wait_exit(&mut self, timeout: Duration) -> Option<i32> {
        let child = self.0.as_mut().unwrap();
        let deadline = Instant::now() + timeout;
        loop {
            if let Some(status) = child.try_wait().unwrap() {
                self.0 = None;
                return status.code();
            }
            if Instant::now() >= deadline {
                return None;
            }
            std::thread::sleep(Duration::from_millis(100));
        }
    }
}

impl Drop for ChildGuard {
    fn drop(&mut self) {
        if let Some(mut c) = self.0.take() {
            let _ = c.kill();
            let _ = c.wait();
        }
    }
}

async fn wait_http_200(client: &reqwest::Client, url: &str, child: &mut ChildGuard) {
    let deadline = Instant::now() + Duration::from_secs(45);
    loop {
        if let Some(status) = child.0.as_mut().unwrap().try_wait().unwrap() {
            panic!("launch.sh exited early ({status}) while waiting for {url}");
        }
        if let Ok(resp) = client.get(url).timeout(Duration::from_secs(1)).send().await
            && resp.status().is_success()
        {
            return;
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for HTTP 200 on {url}"
        );
        tokio::time::sleep(Duration::from_millis(150)).await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn launch_sh_full_stack_launcher_and_serve_e2e() {
    if !has_cuda_gpu() {
        eprintln!("skipping launch_sh_e2e: no CUDA GPU available");
        return;
    }
    let root = repo_root();
    let release_launcher = root.join("target/release/infernix-launcher");
    let release_serve = root.join("target/release/infernix-serve");
    if !release_launcher.is_file() || !release_serve.is_file() {
        eprintln!("skipping launch_sh_e2e: release binaries not built yet");
        return;
    }

    let tmp = unique_tmp("launch_sh");
    let data_dir = tmp.join("data");
    let models_dir = tmp.join("models");
    fs::create_dir_all(&data_dir).unwrap();
    fs::create_dir_all(&models_dir).unwrap();
    let model_path = models_dir.join("qwen3.5-launch-e2e.infernix");
    write_q35_artifact(&model_path);

    let client = reqwest::Client::new();

    // Part A: Direct `--serve` mode via `./launch.sh` + `INFERNIX_DEFAULT_MODEL`
    let serve_port = free_port();
    let serve_child = Command::new(root.join("launch.sh"))
        .args([
            "--serve",
            "--no-build",
            "--port",
            &serve_port.to_string(),
            "--",
            "--kv-capacity",
            "256",
            "--max-context",
            "256",
        ])
        .env("INFERNIX_DEFAULT_MODEL", &model_path)
        .env("NO_COLOR", "1")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let mut serve_guard = ChildGuard(Some(serve_child));
    let serve_base = format!("http://127.0.0.1:{serve_port}");
    wait_http_200(&client, &format!("{serve_base}/health"), &mut serve_guard).await;

    let models_json: Value = client
        .get(format!("{serve_base}/v1/models"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(models_json["data"][0]["id"], "qwen3.5-launch-e2e");

    let chat_json: Value = client
        .post(format!("{serve_base}/v1/chat/completions"))
        .json(&json!({
            "model": "qwen3.5-launch-e2e",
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
    assert_eq!(chat_json["usage"]["completion_tokens"], 3);

    send_signal(serve_guard.pid(), "-TERM");
    let serve_rc = serve_guard
        .wait_exit(Duration::from_secs(15))
        .expect("launch.sh --serve did not exit cleanly on SIGTERM");
    assert_eq!(serve_rc, 0, "expected exit 0 on SIGTERM in --serve mode");

    // Part B: Default launcher mode via `./launch.sh`
    let lch_port = free_port();
    let lch_child = Command::new(root.join("launch.sh"))
        .args([
            "--no-build",
            "--no-browser",
            "--port",
            &lch_port.to_string(),
            "--data-dir",
            &data_dir.to_string_lossy(),
            "--",
            "--no-autoload",
        ])
        .env("INFERNIX_DEFAULT_MODEL", "none")
        .env("NO_COLOR", "1")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let mut lch_guard = ChildGuard(Some(lch_child));
    let lch_base = format!("http://127.0.0.1:{lch_port}");
    wait_http_200(
        &client,
        &format!("{lch_base}/launcher/api/session"),
        &mut lch_guard,
    )
    .await;

    let html = client
        .get(format!("{lch_base}/"))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(html.contains("<title>Infernix Launcher</title>"));

    // CORS preflight on /v1/chat/completions must succeed with 204 even with API keys set and no model loaded
    let created_key: Value = client
        .post(format!("{lch_base}/launcher/api/keys"))
        .json(&json!({ "name": "cors-check", "scope": "api" }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let opt_resp = client
        .request(
            reqwest::Method::OPTIONS,
            format!("{lch_base}/v1/chat/completions"),
        )
        .send()
        .await
        .unwrap();
    assert_eq!(opt_resp.status().as_u16(), 204);
    client
        .delete(format!(
            "{lch_base}/launcher/api/keys/{}",
            created_key["id"].as_str().unwrap()
        ))
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap();

    // Register model dir, configure, load child infernix-serve, and run proxied inference
    let lib: Value = client
        .post(format!("{lch_base}/launcher/api/dirs"))
        .json(&json!({ "path": models_dir.to_string_lossy() }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let cfg_id = lib["configs"][0]["id"].as_str().unwrap().to_owned();
    client
        .put(format!("{lch_base}/launcher/api/models/{cfg_id}/config"))
        .json(&json!({
            "args": ["--kv-capacity", "256", "--max-context", "256"]
        }))
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap();

    let inst: Value = client
        .post(format!("{lch_base}/launcher/api/models/{cfg_id}/load"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(inst["status"], "ready");
    let child_serve_pid = inst["pid"].as_u64().unwrap() as u32;
    assert!(pid_alive(child_serve_pid));

    let proxied: Value = client
        .post(format!("{lch_base}/v1/chat/completions"))
        .json(&json!({
            "model": "qwen3.5-launch-e2e",
            "messages": [{"role": "user", "content": "ping"}],
            "max_completion_tokens": 2,
            "temperature": 0.0
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(proxied["usage"]["completion_tokens"], 2);

    // Send SIGINT to launch.sh and verify clean teardown of launcher, child serve, and lockfile
    send_signal(lch_guard.pid(), "-INT");
    let lch_rc = lch_guard
        .wait_exit(Duration::from_secs(15))
        .expect("launch.sh launcher did not exit cleanly on SIGINT");
    assert_eq!(lch_rc, 0, "expected exit 0 on SIGINT in launcher mode");

    // Allow brief OS reap of child infernix-serve
    let reap_deadline = Instant::now() + Duration::from_secs(5);
    while pid_alive(child_serve_pid) && Instant::now() < reap_deadline {
        std::thread::sleep(Duration::from_millis(100));
    }
    assert!(
        !pid_alive(child_serve_pid),
        "child infernix-serve PID {child_serve_pid} was orphaned after SIGINT!"
    );
    assert!(
        !data_dir.join("infernix-launcher.lock").exists(),
        "infernix-launcher.lock was not cleaned up on shutdown!"
    );

    let _ = fs::remove_dir_all(&tmp);
}
