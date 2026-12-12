//! Child `infernix-serve` OS process supervisor, log capture, `--plan` runner, and watchdog.

use std::collections::VecDeque;
use std::net::TcpListener;
use std::path::Path;
use std::process::Stdio;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::{Child, Command};

use crate::args::{MANAGED_FLAGS, remove_flag};
use crate::error::{LauncherError, LauncherResult};
use crate::store::now_ms;
use crate::types::{ArtifactEntry, InstanceSnapshot, InstanceStatus, LogLine, ModelConfig};

pub struct Supervisor {
    client: reqwest::Client,
    snapshot: Mutex<InstanceSnapshot>,
    logs: Arc<Mutex<VecDeque<LogLine>>>,
    next_log_seq: Arc<Mutex<u64>>,
    child: tokio::sync::Mutex<Option<Child>>,
    restart_times: Mutex<VecDeque<Instant>>,
}

impl Supervisor {
    pub fn new(client: reqwest::Client) -> Self {
        Self {
            client,
            snapshot: Mutex::new(InstanceSnapshot::default()),
            logs: Arc::new(Mutex::new(VecDeque::with_capacity(2000))),
            next_log_seq: Arc::new(Mutex::new(1)),
            child: tokio::sync::Mutex::new(None),
            restart_times: Mutex::new(VecDeque::new()),
        }
    }

    pub fn snapshot(&self) -> InstanceSnapshot {
        self.snapshot.lock().unwrap().clone()
    }

    pub fn logs_since(&self, after_seq: u64, limit: usize) -> (Vec<LogLine>, u64) {
        let g = self.logs.lock().unwrap();
        let items: Vec<LogLine> = g
            .iter()
            .filter(|l| l.seq > after_seq)
            .take(limit)
            .cloned()
            .collect();
        let next = items.last().map_or(after_seq, |l| l.seq);
        (items, next)
    }

    pub fn touch_activity(&self) {
        self.snapshot.lock().unwrap().last_activity_at = Some(now_ms());
    }

    pub async fn run_plan(
        &self,
        serve_exe: &Path,
        artifact_path: &str,
        raw_args: &[String],
    ) -> LauncherResult<serde_json::Value> {
        let mut args = raw_args.to_vec();
        for &f in MANAGED_FLAGS {
            remove_flag(&mut args, f);
        }
        let out = Command::new(serve_exe)
            .arg(artifact_path)
            .args(&args)
            .arg("--plan")
            .arg("-")
            .output()
            .await?;
        let stdout = String::from_utf8_lossy(&out.stdout);
        serde_json::from_str(&stdout).map_err(|e| {
            let stderr = String::from_utf8_lossy(&out.stderr);
            LauncherError::BadGateway(format!(
                "infernix-serve --plan parse failed ({e}): {stderr}"
            ))
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn start_model(
        &self,
        serve_exe: &Path,
        config: &ModelConfig,
        artifact: &ArtifactEntry,
        requested_port: u16,
        load_timeout_s: u32,
        stop_timeout_s: u32,
        persist_prefix_dir: Option<&Path>,
    ) -> LauncherResult<InstanceSnapshot> {
        self.stop_model(stop_timeout_s).await;

        let port = if requested_port == 0 {
            pick_free_port()?
        } else {
            requested_port
        };

        let mut args = config.args.clone();
        for &f in MANAGED_FLAGS {
            remove_flag(&mut args, f);
        }
        if let Some(dir) = persist_prefix_dir
            && crate::args::find_flag(&args, "--prefix-cache-file").is_none()
        {
            args.push("--prefix-cache-file".into());
            args.push(
                dir.join(format!("prefix-{}.bin", artifact.key))
                    .to_string_lossy()
                    .into_owned(),
            );
        }

        let mut cmd = Command::new(serve_exe);
        cmd.arg(&artifact.path)
            .args(&args)
            .arg("--host")
            .arg("127.0.0.1")
            .arg("--port")
            .arg(port.to_string())
            .arg("--model-id")
            .arg(&config.id)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        for ev in &config.env {
            cmd.env(&ev.name, &ev.value);
        }

        let mut child = cmd.spawn().map_err(|e| {
            LauncherError::BadGateway(format!("failed to spawn {}: {e}", serve_exe.display()))
        })?;
        let pid = child.id();

        if let Some(out) = child.stdout.take() {
            spawn_log_reader(out, "stdout", &self.logs, &self.next_log_seq);
        }
        if let Some(err) = child.stderr.take() {
            spawn_log_reader(err, "stderr", &self.logs, &self.next_log_seq);
        }

        {
            let mut s = self.snapshot.lock().unwrap();
            s.status = InstanceStatus::Starting;
            s.config_id = Some(config.id.clone());
            s.artifact_key = Some(artifact.key.clone());
            s.model_name = Some(config.name.clone());
            s.pid = pid;
            s.port = Some(port);
            s.started_at = Some(now_ms());
            s.ready_at = None;
            s.last_error = None;
        }
        *self.child.lock().await = Some(child);

        let health_url = format!("http://127.0.0.1:{port}/health");
        let deadline = Instant::now() + Duration::from_secs(u64::from(load_timeout_s.max(5)));
        loop {
            if let Some(code) = self.poll_child_exit().await {
                let err_msg = format!("infernix-serve exited prematurely with status {code:?}");
                let mut s = self.snapshot.lock().unwrap();
                s.status = InstanceStatus::Error;
                s.pid = None;
                s.port = None;
                s.last_error = Some(err_msg.clone());
                return Err(LauncherError::BadGateway(err_msg));
            }
            if let Ok(r) = self
                .client
                .get(&health_url)
                .timeout(Duration::from_millis(500))
                .send()
                .await
                && r.status().is_success()
            {
                let mut s = self.snapshot.lock().unwrap();
                s.status = InstanceStatus::Ready;
                s.ready_at = Some(now_ms());
                s.last_activity_at = Some(now_ms());
                return Ok(s.clone());
            }
            if Instant::now() >= deadline {
                self.stop_model(5).await;
                let msg =
                    format!("infernix-serve failed /health readiness within {load_timeout_s}s");
                let mut s = self.snapshot.lock().unwrap();
                s.status = InstanceStatus::Error;
                s.last_error = Some(msg.clone());
                return Err(LauncherError::ServiceUnavailable(msg));
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
    }

    pub async fn stop_model(&self, stop_timeout_s: u32) {
        {
            let mut s = self.snapshot.lock().unwrap();
            if s.pid.is_none() && matches!(s.status, InstanceStatus::Stopped) {
                return;
            }
            s.status = InstanceStatus::Stopping;
        }
        let mut guard = self.child.lock().await;
        if let Some(mut child) = guard.take() {
            #[cfg(unix)]
            if let Some(pid) = child.id() {
                unsafe {
                    libc::kill(pid as libc::pid_t, libc::SIGTERM);
                }
            }
            #[cfg(windows)]
            {
                let _ = stop_timeout_s;
                let _ = child.kill().await;
                let _ = child.wait().await;
            }
            #[cfg(not(windows))]
            {
                let wait_dur = Duration::from_secs(u64::from(stop_timeout_s.max(1)));
                if tokio::time::timeout(wait_dur, child.wait()).await.is_err() {
                    let _ = child.kill().await;
                    let _ = child.wait().await;
                }
            }
        }
        let mut s = self.snapshot.lock().unwrap();
        s.status = InstanceStatus::Stopped;
        s.pid = None;
        s.port = None;
        s.config_id = None;
        s.artifact_key = None;
        s.model_name = None;
    }

    pub async fn poll_child_exit(&self) -> Option<Option<i32>> {
        let mut guard = self.child.lock().await;
        let child = guard.as_mut()?;
        match child.try_wait() {
            Ok(Some(status)) => {
                *guard = None;
                Some(status.code())
            }
            _ => None,
        }
    }

    pub async fn check_health(&self) -> bool {
        let port = self.snapshot.lock().unwrap().port;
        let Some(p) = port else {
            return false;
        };
        matches!(
            self.client
                .get(format!("http://127.0.0.1:{p}/health"))
                .timeout(Duration::from_secs(2))
                .send()
                .await,
            Ok(r) if r.status().is_success()
        )
    }

    pub fn can_restart_and_record(&self) -> bool {
        let lt = &infernix_core::tuning::active_tuning().launcher;
        let now = Instant::now();
        let mut g = self.restart_times.lock().unwrap();
        while let Some(&front) = g.front() {
            if now.duration_since(front) > Duration::from_secs(lt.crash_loop_window_secs) {
                g.pop_front();
            } else {
                break;
            }
        }
        if g.len() >= lt.crash_loop_max_restarts {
            self.snapshot.lock().unwrap().restarts_in_window = g.len() as u32;
            return false;
        }
        g.push_back(now);
        self.snapshot.lock().unwrap().restarts_in_window = g.len() as u32;
        true
    }
}

fn spawn_log_reader<R: tokio::io::AsyncRead + Unpin + Send + 'static>(
    reader: R,
    stream: &'static str,
    logs: &Arc<Mutex<VecDeque<LogLine>>>,
    next_seq: &Arc<Mutex<u64>>,
) {
    let logs = Arc::clone(logs);
    let next_seq = Arc::clone(next_seq);
    tokio::spawn(async move {
        let mut lines = BufReader::new(reader).lines();
        while let Ok(Some(line)) = lines.next_line().await {
            let mut seq_g = next_seq.lock().unwrap();
            let seq = *seq_g;
            *seq_g += 1;
            drop(seq_g);
            let mut g = logs.lock().unwrap();
            let cap = infernix_core::tuning::active_tuning()
                .launcher
                .child_logs_cap
                .max(1);
            while g.len() >= cap {
                g.pop_front();
            }
            g.push_back(LogLine {
                seq,
                t: now_ms(),
                stream: stream.into(),
                line,
            });
        }
    });
}

fn pick_free_port() -> LauncherResult<u16> {
    let listener = TcpListener::bind("127.0.0.1:0")?;
    Ok(listener.local_addr()?.port())
}
