//! Ablation Python subprocess runner and GitHub Releases checker.

use std::path::PathBuf;
use std::process::Stdio;
use std::sync::{Arc, Mutex};

use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::Command;

use crate::error::{LauncherError, LauncherResult};
use crate::store::now_ms;
use crate::types::{AblationState, ReleaseInfo};

pub struct AblationRunner {
    state: Arc<Mutex<AblationState>>,
}

impl AblationRunner {
    pub fn new(ablate_dir: Option<PathBuf>) -> Self {
        let (python_path, python_version) = detect_python();
        Self {
            state: Arc::new(Mutex::new(AblationState {
                python_path,
                python_version,
                ablate_dir: ablate_dir.map(|p| p.to_string_lossy().into_owned()),
                running: false,
                pid: None,
                active_run: None,
                last_exit_code: None,
                last_error: None,
                output_lines: Vec::new(),
            })),
        }
    }

    pub fn state(&self) -> AblationState {
        self.state.lock().unwrap().clone()
    }

    pub fn set_ablate_dir(&self, dir: Option<String>) {
        self.state.lock().unwrap().ablate_dir = dir;
    }

    pub fn redetect_python(&self, override_path: Option<&str>) -> AblationState {
        let (p, v) = if let Some(custom) = override_path {
            probe_python(custom)
        } else {
            detect_python()
        };
        let mut g = self.state.lock().unwrap();
        g.python_path = p;
        g.python_version = v;
        g.clone()
    }

    pub fn start_run(&self, args: Vec<String>, run_name: String) -> LauncherResult<AblationState> {
        let (py, dir) = {
            let mut g = self.state.lock().unwrap();
            if g.running {
                return Err(LauncherError::Conflict(
                    "ablation run already in progress".into(),
                ));
            }
            let py = g
                .python_path
                .clone()
                .ok_or_else(|| LauncherError::InvalidRequest("python3 not detected".into()))?;
            let dir = g.ablate_dir.clone().ok_or_else(|| {
                LauncherError::InvalidRequest("--ablate-tool directory not configured".into())
            })?;
            g.running = true;
            g.active_run = Some(run_name);
            g.last_error = None;
            g.output_lines.clear();
            (py, dir)
        };

        let script = PathBuf::from(&dir).join("ablate.py");
        if !script.exists() {
            let mut g = self.state.lock().unwrap();
            g.running = false;
            g.last_error = Some(format!("missing {}", script.display()));
            return Err(LauncherError::NotFound(format!(
                "ablate script not found: {}",
                script.display()
            )));
        }

        let state = Arc::clone(&self.state);
        tokio::spawn(async move {
            let mut cmd = Command::new(&py);
            cmd.arg(&script)
                .args(&args)
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .kill_on_drop(true);
            match cmd.spawn() {
                Ok(mut child) => {
                    {
                        state.lock().unwrap().pid = child.id();
                    }
                    if let Some(stdout) = child.stdout.take() {
                        let st = Arc::clone(&state);
                        tokio::spawn(async move {
                            let mut lines = BufReader::new(stdout).lines();
                            while let Ok(Some(l)) = lines.next_line().await {
                                let mut g = st.lock().unwrap();
                                if g.output_lines.len() >= 500 {
                                    g.output_lines.remove(0);
                                }
                                g.output_lines.push(l);
                            }
                        });
                    }
                    let status = child.wait().await;
                    let mut g = state.lock().unwrap();
                    g.running = false;
                    g.pid = None;
                    match status {
                        Ok(es) => g.last_exit_code = es.code(),
                        Err(e) => g.last_error = Some(e.to_string()),
                    }
                }
                Err(e) => {
                    let mut g = state.lock().unwrap();
                    g.running = false;
                    g.last_error = Some(e.to_string());
                }
            }
        });
        Ok(self.state())
    }

    pub fn stop_run(&self) {
        let pid = self.state.lock().unwrap().pid;
        if let Some(p) = pid {
            #[cfg(unix)]
            unsafe {
                libc::kill(p as libc::pid_t, libc::SIGTERM);
            }
            #[cfg(windows)]
            {
                const PROCESS_TERMINATE: u32 = 0x0001;
                #[link(name = "kernel32")]
                unsafe extern "system" {
                    fn OpenProcess(
                        desired_access: u32,
                        inherit_handle: i32,
                        process_id: u32,
                    ) -> *mut std::ffi::c_void;
                    fn TerminateProcess(process: *mut std::ffi::c_void, exit_code: u32) -> i32;
                    fn CloseHandle(object: *mut std::ffi::c_void) -> i32;
                }
                let handle = unsafe { OpenProcess(PROCESS_TERMINATE, 0, p) };
                if !handle.is_null() {
                    unsafe {
                        TerminateProcess(handle, 1);
                        CloseHandle(handle);
                    }
                }
            }
            let _ = p;
        }
    }
}

fn detect_python() -> (Option<String>, Option<String>) {
    for bin in ["python3", "python"] {
        let (p, v) = probe_python(bin);
        if p.is_some() {
            return (p, v);
        }
    }
    (None, None)
}

fn probe_python(bin: &str) -> (Option<String>, Option<String>) {
    if let Ok(out) = std::process::Command::new(bin).arg("--version").output()
        && out.status.success()
    {
        let ver = String::from_utf8_lossy(&out.stdout)
            .trim()
            .if_empty_then(|| String::from_utf8_lossy(&out.stderr).trim().to_owned());
        return (Some(bin.to_owned()), Some(ver));
    }
    (None, None)
}

trait StrIfEmpty {
    fn if_empty_then(self, f: impl FnOnce() -> String) -> String;
}
impl StrIfEmpty for &str {
    fn if_empty_then(self, f: impl FnOnce() -> String) -> String {
        if self.is_empty() {
            f()
        } else {
            self.to_owned()
        }
    }
}

pub async fn check_latest_release(client: &reqwest::Client, current_version: &str) -> ReleaseInfo {
    let url = "https://api.github.com/repos/Wallawalla47/Infernix/releases/latest";
    let res = client
        .get(url)
        .header("User-Agent", "infernix-launcher/0.1")
        .send()
        .await;
    match res {
        Ok(resp) if resp.status().is_success() => {
            let v: serde_json::Value = resp.json().await.unwrap_or_default();
            let tag = v
                .get("tag_name")
                .and_then(|x| x.as_str())
                .map(str::to_owned);
            let html = v
                .get("html_url")
                .and_then(|x| x.as_str())
                .map(str::to_owned);
            let update_available = tag
                .as_deref()
                .is_some_and(|t| t.trim_start_matches('v') != current_version);
            ReleaseInfo {
                current_version: current_version.to_owned(),
                latest_version: tag,
                release_url: html,
                update_available,
                checked_at: Some(now_ms()),
                error: None,
            }
        }
        Ok(resp) => ReleaseInfo {
            current_version: current_version.to_owned(),
            latest_version: None,
            release_url: None,
            update_available: false,
            checked_at: Some(now_ms()),
            error: Some(format!("GitHub API HTTP {}", resp.status())),
        },
        Err(e) => ReleaseInfo {
            current_version: current_version.to_owned(),
            latest_version: None,
            release_url: None,
            update_available: false,
            checked_at: Some(now_ms()),
            error: Some(e.to_string()),
        },
    }
}
