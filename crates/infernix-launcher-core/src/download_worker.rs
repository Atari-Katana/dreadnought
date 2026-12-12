//! Background download worker, URL/path validation, and streaming SHA-256 verification.

use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use sha2::{Digest, Sha256};
use tokio::sync::{Mutex as AsyncMutex, Notify};

use crate::error::{LauncherError, LauncherResult};
use crate::types::{DownloadJob, DownloadStatus};

#[derive(Clone)]
pub(crate) struct ActiveJobControl {
    pub(crate) generation: u64,
    pub(crate) paused: Arc<AtomicBool>,
    pub(crate) cancelled: Arc<AtomicBool>,
    pub(crate) notify: Arc<Notify>,
    pub(crate) io_lock: Arc<AsyncMutex<()>>,
}

pub(crate) fn validate_base_url(raw: Option<&str>) -> LauncherResult<Option<String>> {
    let Some(b) = raw else {
        return Ok(None);
    };
    let trimmed = b.trim().trim_end_matches('/');
    let lower = trimmed.to_ascii_lowercase();
    let rest = if let Some(r) = lower.strip_prefix("https://") {
        r
    } else if let Some(r) = lower.strip_prefix("http://") {
        r
    } else {
        return Err(LauncherError::InvalidRequest(format!(
            "invalid base_url '{b}'"
        )));
    };
    if rest.is_empty() || rest.starts_with('/') {
        return Err(LauncherError::InvalidRequest(format!(
            "invalid base_url '{b}'"
        )));
    }
    Ok(Some(trimmed.to_owned()))
}

pub(crate) fn validate_relative_file(file: &str) -> LauncherResult<&str> {
    let clean = file.trim_start_matches('/');
    if clean.is_empty() || clean.contains('\\') {
        return Err(LauncherError::InvalidRequest(format!(
            "unsafe file path '{file}'"
        )));
    }
    let mut comps = Path::new(clean).components();
    if comps.next().is_none()
        || !Path::new(clean)
            .components()
            .all(|c| matches!(c, Component::Normal(_)))
    {
        return Err(LauncherError::InvalidRequest(format!(
            "unsafe file path '{file}'"
        )));
    }
    Ok(clean)
}

fn set_failed(jobs: &Arc<Mutex<Vec<DownloadJob>>>, id: &str, msg: String) {
    let mut g = jobs.lock().unwrap();
    if let Some(j) = g.iter_mut().find(|j| j.id == id) {
        j.status = DownloadStatus::Failed;
        j.error = Some(msg);
    }
}

fn remove_control_if_current(
    controls: &Arc<Mutex<HashMap<String, ActiveJobControl>>>,
    id: &str,
    generation: u64,
) {
    let mut g = controls.lock().unwrap();
    if g.get(id).is_some_and(|c| c.generation == generation) {
        g.remove(id);
    }
}

pub(crate) async fn run_download_job(
    id: String,
    client: reqwest::Client,
    jobs: Arc<Mutex<Vec<DownloadJob>>>,
    controls: Arc<Mutex<HashMap<String, ActiveJobControl>>>,
    ctrl: ActiveJobControl,
    hf_token: String,
    verify: bool,
) {
    let _io_guard = ctrl.io_lock.lock().await;
    let part_path_opt = jobs
        .lock()
        .unwrap()
        .iter()
        .find(|j| j.id == id)
        .map(|j| PathBuf::from(format!("{}.part", j.dest_path)));
    if ctrl.cancelled.load(Ordering::Acquire) {
        if let Some(p) = part_path_opt {
            let _ = fs::remove_file(p);
        }
        remove_control_if_current(&controls, &id, ctrl.generation);
        return;
    }
    if ctrl.paused.load(Ordering::Acquire) {
        remove_control_if_current(&controls, &id, ctrl.generation);
        return;
    }
    let Some(job) = jobs.lock().unwrap().iter().find(|j| j.id == id).cloned() else {
        remove_control_if_current(&controls, &id, ctrl.generation);
        return;
    };
    let part_path = PathBuf::from(format!("{}.part", job.dest_path));
    if let Some(p) = part_path.parent() {
        let _ = fs::create_dir_all(p);
    }
    let existing_len = fs::metadata(&part_path).map_or(0, |m| m.len());
    {
        let mut g = jobs.lock().unwrap();
        if let Some(j) = g.iter_mut().find(|j| j.id == id) {
            j.status = DownloadStatus::Downloading;
            j.downloaded_bytes = existing_len;
        }
    }

    let lt = infernix_core::tuning::active_tuning().launcher.clone();
    let max_retries = lt.download_max_retries;
    let base_backoff_ms = lt.download_retry_backoff_ms.max(50);

    let mut resp_opt = None;
    let mut last_err = String::new();
    for attempt in 0..=max_retries {
        if ctrl.cancelled.load(Ordering::Acquire) || ctrl.paused.load(Ordering::Acquire) {
            remove_control_if_current(&controls, &id, ctrl.generation);
            return;
        }
        let mut req = client
            .get(&job.url)
            .header("User-Agent", "infernix-launcher/0.1");
        if !hf_token.trim().is_empty() {
            req = req.bearer_auth(hf_token.trim());
        }
        if existing_len > 0 {
            req = req.header("Range", format!("bytes={existing_len}-"));
        }
        match req.send().await {
            Ok(r) if r.status().is_success() => {
                resp_opt = Some(r);
                break;
            }
            Ok(r) => {
                last_err = format!("HTTP {}", r.status());
                let retryable = r.status().is_server_error() || r.status().as_u16() == 429;
                if !retryable || attempt == max_retries {
                    break;
                }
            }
            Err(e) => {
                last_err = e.to_string();
                if attempt == max_retries {
                    break;
                }
            }
        }
        let delay = base_backoff_ms.saturating_mul(1u64 << attempt.min(6));
        tokio::time::sleep(std::time::Duration::from_millis(delay)).await;
    }
    let mut resp = match resp_opt {
        Some(r) => r,
        None => {
            set_failed(&jobs, &id, last_err);
            remove_control_if_current(&controls, &id, ctrl.generation);
            return;
        }
    };

    let append = resp.status() == reqwest::StatusCode::PARTIAL_CONTENT;
    let total = existing_len * u64::from(append) + resp.content_length().unwrap_or(0);
    {
        let mut g = jobs.lock().unwrap();
        if let Some(j) = g.iter_mut().find(|j| j.id == id) {
            j.total_bytes = total;
            if !append {
                j.downloaded_bytes = 0;
            }
        }
    }

    let Ok(mut file) = OpenOptions::new()
        .create(true)
        .write(true)
        .append(append)
        .truncate(!append)
        .open(&part_path)
    else {
        set_failed(&jobs, &id, "failed to open destination file".into());
        remove_control_if_current(&controls, &id, ctrl.generation);
        return;
    };

    loop {
        let notified = ctrl.notify.notified();
        tokio::pin!(notified);
        notified.as_mut().enable();
        if ctrl.cancelled.load(Ordering::Acquire) {
            drop(file);
            let _ = fs::remove_file(&part_path);
            remove_control_if_current(&controls, &id, ctrl.generation);
            return;
        }
        if ctrl.paused.load(Ordering::Acquire) {
            remove_control_if_current(&controls, &id, ctrl.generation);
            return;
        }
        let next = tokio::select! {
            biased;
            _ = &mut notified => continue,
            res = resp.chunk() => res,
        };
        match next {
            Ok(Some(chunk)) => {
                if let Err(e) = file.write_all(&chunk) {
                    set_failed(&jobs, &id, e.to_string());
                    remove_control_if_current(&controls, &id, ctrl.generation);
                    return;
                }
                let mut g = jobs.lock().unwrap();
                if let Some(j) = g.iter_mut().find(|j| j.id == id) {
                    j.downloaded_bytes += chunk.len() as u64;
                }
            }
            Ok(None) => break,
            Err(e) => {
                set_failed(&jobs, &id, e.to_string());
                remove_control_if_current(&controls, &id, ctrl.generation);
                return;
            }
        }
    }
    drop(file);

    if verify && let Some(exp) = &job.expected_sha256 {
        if ctrl.cancelled.load(Ordering::Acquire) {
            let _ = fs::remove_file(&part_path);
            remove_control_if_current(&controls, &id, ctrl.generation);
            return;
        }
        if ctrl.paused.load(Ordering::Acquire) {
            remove_control_if_current(&controls, &id, ctrl.generation);
            return;
        }
        {
            let mut g = jobs.lock().unwrap();
            if let Some(j) = g.iter_mut().find(|j| j.id == id) {
                j.status = DownloadStatus::Verifying;
            }
        }
        let mut hasher = Sha256::new();
        let mut part_file = match File::open(&part_path) {
            Ok(f) => f,
            Err(e) => {
                set_failed(&jobs, &id, format!("SHA-256 open error: {e}"));
                remove_control_if_current(&controls, &id, ctrl.generation);
                return;
            }
        };
        let chunk_sz = infernix_core::tuning::active_tuning()
            .launcher
            .download_sha256_chunk_bytes
            .max(4096);
        let mut buf = vec![0u8; chunk_sz];
        loop {
            if ctrl.cancelled.load(Ordering::Acquire) {
                let _ = fs::remove_file(&part_path);
                remove_control_if_current(&controls, &id, ctrl.generation);
                return;
            }
            if ctrl.paused.load(Ordering::Acquire) {
                remove_control_if_current(&controls, &id, ctrl.generation);
                return;
            }
            match part_file.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => hasher.update(&buf[..n]),
                Err(e) => {
                    set_failed(&jobs, &id, format!("SHA-256 read error: {e}"));
                    remove_control_if_current(&controls, &id, ctrl.generation);
                    return;
                }
            }
        }
        let actual = hex::encode(hasher.finalize());
        if !actual.eq_ignore_ascii_case(exp) {
            set_failed(
                &jobs,
                &id,
                format!("SHA-256 verification mismatch: expected {exp}, got {actual}"),
            );
            remove_control_if_current(&controls, &id, ctrl.generation);
            return;
        }
    }

    if ctrl.cancelled.load(Ordering::Acquire) {
        let _ = fs::remove_file(&part_path);
        remove_control_if_current(&controls, &id, ctrl.generation);
        return;
    }
    if ctrl.paused.load(Ordering::Acquire) {
        remove_control_if_current(&controls, &id, ctrl.generation);
        return;
    }
    if let Err(e) = fs::rename(&part_path, &job.dest_path) {
        set_failed(&jobs, &id, e.to_string());
        remove_control_if_current(&controls, &id, ctrl.generation);
        return;
    }

    {
        let mut g = jobs.lock().unwrap();
        if !ctrl.cancelled.load(Ordering::Acquire)
            && !ctrl.paused.load(Ordering::Acquire)
            && let Some(j) = g.iter_mut().find(|j| j.id == id)
        {
            j.status = DownloadStatus::Completed;
        }
    }
    remove_control_if_current(&controls, &id, ctrl.generation);
}
