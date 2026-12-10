//! Resumable HTTP downloader with pause/resume/cancel controls and SHA-256 verification.

use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use sha2::{Digest, Sha256};
use tokio::sync::{Mutex as AsyncMutex, Notify};

use crate::auth::sha256_hex;
use crate::error::{LauncherError, LauncherResult};
use crate::hf_hub::{hf_resolve_url, valid_repo_id};
use crate::store::now_ms;
use crate::types::{DownloadJob, DownloadRequest, DownloadStatus};

#[derive(Clone)]
struct ActiveJobControl {
    generation: u64,
    paused: Arc<AtomicBool>,
    cancelled: Arc<AtomicBool>,
    notify: Arc<Notify>,
    io_lock: Arc<AsyncMutex<()>>,
}

pub struct DownloadManager {
    client: reqwest::Client,
    jobs: Arc<Mutex<Vec<DownloadJob>>>,
    controls: Arc<Mutex<HashMap<String, ActiveJobControl>>>,
    io_locks: Arc<Mutex<HashMap<String, Arc<AsyncMutex<()>>>>>,
    next_gen: AtomicU64,
}

impl DownloadManager {
    pub fn new(client: reqwest::Client) -> Self {
        Self {
            client,
            jobs: Arc::new(Mutex::new(Vec::new())),
            controls: Arc::new(Mutex::new(HashMap::new())),
            io_locks: Arc::new(Mutex::new(HashMap::new())),
            next_gen: AtomicU64::new(1),
        }
    }

    pub fn list(&self) -> Vec<DownloadJob> {
        self.jobs.lock().unwrap().clone()
    }

    pub fn enqueue(
        &self,
        req: DownloadRequest,
        default_dir: &str,
        hf_token: String,
        verify: bool,
    ) -> LauncherResult<Vec<DownloadJob>> {
        if !valid_repo_id(&req.repo) {
            return Err(LauncherError::InvalidRequest(format!(
                "invalid repo '{}'",
                req.repo
            )));
        }
        if req.files.is_empty() {
            return Err(LauncherError::InvalidRequest(
                "'files' must not be empty".into(),
            ));
        }
        let custom_base = validate_base_url(req.base_url.as_deref())?;
        let rev = if req.revision.trim().is_empty() {
            "main"
        } else {
            req.revision.trim()
        };
        let base_dir = PathBuf::from(req.dest_dir.as_deref().unwrap_or(default_dir));
        let dest_root = base_dir.join(req.repo.replace('/', "--"));
        fs::create_dir_all(&dest_root)?;

        let mut added = Vec::new();
        for (idx, file) in req.files.iter().enumerate() {
            let clean_rel = validate_relative_file(file)?;
            let dest_path = dest_root.join(clean_rel);
            let id = sha256_hex(format!("{}:{clean_rel}:{}:{idx}", req.repo, now_ms()).as_bytes())
                [..12]
                .to_owned();
            let url = match &custom_base {
                Some(base) => format!("{base}/{}/resolve/{rev}/{clean_rel}", req.repo),
                None => hf_resolve_url(&req.repo, rev, clean_rel),
            };
            let expected_sha256 = req
                .sha256
                .get(clean_rel)
                .or_else(|| req.sha256.get(file))
                .map(|s| s.trim().to_ascii_lowercase())
                .filter(|s| !s.is_empty());
            let job = DownloadJob {
                id: id.clone(),
                repo: req.repo.clone(),
                revision: rev.to_owned(),
                file: clean_rel.to_owned(),
                url,
                dest_path: dest_path.to_string_lossy().into_owned(),
                expected_sha256,
                status: DownloadStatus::Queued,
                downloaded_bytes: 0,
                total_bytes: 0,
                error: None,
                created_at: now_ms(),
            };
            self.jobs.lock().unwrap().push(job.clone());
            self.spawn_worker(id, hf_token.clone(), verify);
            added.push(job);
        }
        Ok(added)
    }

    pub fn pause(&self, id: &str) -> LauncherResult<()> {
        let mut jobs = self.jobs.lock().unwrap();
        let Some(job) = jobs.iter_mut().find(|j| j.id == id) else {
            return Err(LauncherError::NotFound(format!(
                "download '{id}' not found"
            )));
        };
        if is_terminal(job.status) {
            return Ok(());
        }
        if let Some(ctrl) = self.controls.lock().unwrap().get(id) {
            ctrl.paused.store(true, Ordering::Release);
            ctrl.notify.notify_waiters();
        }
        job.status = DownloadStatus::Paused;
        Ok(())
    }

    pub fn cancel(&self, id: &str) -> LauncherResult<()> {
        let mut jobs = self.jobs.lock().unwrap();
        let Some(job) = jobs.iter_mut().find(|j| j.id == id) else {
            return Err(LauncherError::NotFound(format!(
                "download '{id}' not found"
            )));
        };
        if is_terminal(job.status) {
            return Ok(());
        }
        if let Some(ctrl) = self.controls.lock().unwrap().get(id) {
            ctrl.cancelled.store(true, Ordering::Release);
            ctrl.notify.notify_waiters();
        } else {
            let _ = fs::remove_file(format!("{}.part", job.dest_path));
        }
        job.status = DownloadStatus::Cancelled;
        Ok(())
    }

    pub fn resume(&self, id: &str, hf_token: String, verify: bool) -> LauncherResult<()> {
        let can_resume = {
            let mut jobs = self.jobs.lock().unwrap();
            let Some(j) = jobs.iter_mut().find(|j| j.id == id) else {
                return Err(LauncherError::NotFound(format!(
                    "download '{id}' not found"
                )));
            };
            if matches!(j.status, DownloadStatus::Paused | DownloadStatus::Failed) {
                if j.status == DownloadStatus::Failed
                    && j.error.as_deref().is_some_and(|e| e.contains("SHA-256"))
                {
                    let _ = fs::remove_file(format!("{}.part", j.dest_path));
                    j.downloaded_bytes = 0;
                }
                j.status = DownloadStatus::Queued;
                j.error = None;
                true
            } else {
                false
            }
        };
        if can_resume {
            self.spawn_worker(id.to_owned(), hf_token, verify);
        }
        Ok(())
    }

    pub fn remove(&self, id: &str) {
        if let Some(c) = self.controls.lock().unwrap().remove(id) {
            c.cancelled.store(true, Ordering::Release);
            c.notify.notify_waiters();
        }
        self.io_locks.lock().unwrap().remove(id);
        self.jobs.lock().unwrap().retain(|j| j.id != id);
    }

    pub fn pause_all(&self) {
        let mut jobs = self.jobs.lock().unwrap();
        let ctrls = self.controls.lock().unwrap();
        for job in jobs.iter_mut() {
            if matches!(
                job.status,
                DownloadStatus::Queued | DownloadStatus::Downloading
            ) {
                if let Some(ctrl) = ctrls.get(&job.id) {
                    ctrl.paused.store(true, Ordering::Release);
                    ctrl.notify.notify_waiters();
                }
                job.status = DownloadStatus::Paused;
            }
        }
    }

    fn spawn_worker(&self, id: String, hf_token: String, verify: bool) {
        let io_lock = self
            .io_locks
            .lock()
            .unwrap()
            .entry(id.clone())
            .or_insert_with(|| Arc::new(AsyncMutex::new(())))
            .clone();
        let generation = self.next_gen.fetch_add(1, Ordering::Relaxed);
        let ctrl = ActiveJobControl {
            generation,
            paused: Arc::new(AtomicBool::new(false)),
            cancelled: Arc::new(AtomicBool::new(false)),
            notify: Arc::new(Notify::new()),
            io_lock,
        };
        self.controls
            .lock()
            .unwrap()
            .insert(id.clone(), ctrl.clone());
        let client = self.client.clone();
        let jobs = Arc::clone(&self.jobs);
        let controls = Arc::clone(&self.controls);
        tokio::spawn(async move {
            run_download_job(id, client, jobs, controls, ctrl, hf_token, verify).await;
        });
    }
}

fn is_terminal(status: DownloadStatus) -> bool {
    matches!(
        status,
        DownloadStatus::Completed | DownloadStatus::Failed | DownloadStatus::Cancelled
    )
}

fn validate_base_url(raw: Option<&str>) -> LauncherResult<Option<String>> {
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

fn validate_relative_file(file: &str) -> LauncherResult<&str> {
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

async fn run_download_job(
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

    let mut req = client
        .get(&job.url)
        .header("User-Agent", "infernix-launcher/0.1");
    if !hf_token.trim().is_empty() {
        req = req.bearer_auth(hf_token.trim());
    }
    if existing_len > 0 {
        req = req.header("Range", format!("bytes={existing_len}-"));
    }

    let mut resp = match req.send().await {
        Ok(r) if r.status().is_success() => r,
        Ok(r) => {
            set_failed(&jobs, &id, format!("HTTP {}", r.status()));
            remove_control_if_current(&controls, &id, ctrl.generation);
            return;
        }
        Err(e) => {
            set_failed(&jobs, &id, e.to_string());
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
            _ = ctrl.notify.notified() => continue,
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
        let mut buf = vec![0u8; 64 * 1024];
        loop {
            if ctrl.cancelled.load(Ordering::Acquire) {
                let _ = fs::remove_file(&part_path);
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
    if let Err(e) = fs::rename(&part_path, &job.dest_path) {
        set_failed(&jobs, &id, e.to_string());
        remove_control_if_current(&controls, &id, ctrl.generation);
        return;
    }

    let mut g = jobs.lock().unwrap();
    if let Some(j) = g.iter_mut().find(|j| j.id == id) {
        j.status = DownloadStatus::Completed;
    }
    drop(g);
    remove_control_if_current(&controls, &id, ctrl.generation);
}
