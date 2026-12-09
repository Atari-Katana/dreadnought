//! Resumable HTTP downloader with pause/resume/cancel controls and SHA-256 verification.

use std::collections::HashMap;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use sha2::{Digest, Sha256};

use crate::auth::sha256_hex;
use crate::error::{LauncherError, LauncherResult};
use crate::hf_hub::{hf_resolve_url, valid_repo_id};
use crate::store::now_ms;
use crate::types::{DownloadJob, DownloadRequest, DownloadStatus};

struct ActiveJobControl {
    paused: Arc<AtomicBool>,
    cancelled: Arc<AtomicBool>,
}

pub struct DownloadManager {
    client: reqwest::Client,
    jobs: Arc<Mutex<Vec<DownloadJob>>>,
    controls: Arc<Mutex<HashMap<String, ActiveJobControl>>>,
}

impl DownloadManager {
    pub fn new(client: reqwest::Client) -> Self {
        Self {
            client,
            jobs: Arc::new(Mutex::new(Vec::new())),
            controls: Arc::new(Mutex::new(HashMap::new())),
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
        let base_dir = PathBuf::from(req.dest_dir.as_deref().unwrap_or(default_dir));
        let repo_folder = req.repo.replace('/', "--");
        let dest_root = base_dir.join(repo_folder);
        fs::create_dir_all(&dest_root)?;

        let mut added = Vec::new();
        for (idx, file) in req.files.iter().enumerate() {
            let clean_rel = file.trim_start_matches('/');
            if clean_rel.contains("..") {
                return Err(LauncherError::InvalidRequest(format!(
                    "unsafe file path '{file}'"
                )));
            }
            let dest_path = dest_root.join(clean_rel);
            let id = sha256_hex(format!("{}:{clean_rel}:{}:{idx}", req.repo, now_ms()).as_bytes())
                [..12]
                .to_owned();
            let job = DownloadJob {
                id: id.clone(),
                repo: req.repo.clone(),
                revision: req.revision.clone(),
                file: clean_rel.to_owned(),
                url: hf_resolve_url(&req.repo, &req.revision, clean_rel),
                dest_path: dest_path.to_string_lossy().into_owned(),
                expected_sha256: None,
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
        let ctrls = self.controls.lock().unwrap();
        let ctrl = ctrls
            .get(id)
            .ok_or_else(|| LauncherError::NotFound(format!("download '{id}' not found")))?;
        ctrl.paused.store(true, Ordering::Release);
        self.update_status(id, DownloadStatus::Paused, None);
        Ok(())
    }

    pub fn cancel(&self, id: &str) -> LauncherResult<()> {
        let ctrls = self.controls.lock().unwrap();
        let ctrl = ctrls
            .get(id)
            .ok_or_else(|| LauncherError::NotFound(format!("download '{id}' not found")))?;
        ctrl.cancelled.store(true, Ordering::Release);
        self.update_status(id, DownloadStatus::Cancelled, None);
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
        }
        self.jobs.lock().unwrap().retain(|j| j.id != id);
    }

    pub fn pause_all(&self) {
        for ctrl in self.controls.lock().unwrap().values() {
            ctrl.paused.store(true, Ordering::Release);
        }
    }

    fn update_status(&self, id: &str, status: DownloadStatus, err: Option<String>) {
        let mut jobs = self.jobs.lock().unwrap();
        if let Some(j) = jobs.iter_mut().find(|j| j.id == id) {
            j.status = status;
            if let Some(e) = err {
                j.error = Some(e);
            }
        }
    }

    fn spawn_worker(&self, id: String, hf_token: String, verify: bool) {
        let paused = Arc::new(AtomicBool::new(false));
        let cancelled = Arc::new(AtomicBool::new(false));
        self.controls.lock().unwrap().insert(
            id.clone(),
            ActiveJobControl {
                paused: Arc::clone(&paused),
                cancelled: Arc::clone(&cancelled),
            },
        );
        let client = self.client.clone();
        let jobs = Arc::clone(&self.jobs);
        tokio::spawn(async move {
            run_download_job(id, client, jobs, paused, cancelled, hf_token, verify).await;
        });
    }
}

async fn run_download_job(
    id: String,
    client: reqwest::Client,
    jobs: Arc<Mutex<Vec<DownloadJob>>>,
    paused: Arc<AtomicBool>,
    cancelled: Arc<AtomicBool>,
    hf_token: String,
    verify: bool,
) {
    let Some(job) = jobs.lock().unwrap().iter().find(|j| j.id == id).cloned() else {
        return;
    };
    let part_path = PathBuf::from(format!("{}.part", job.dest_path));
    if let Some(p) = part_path.parent() {
        let _ = fs::create_dir_all(p);
    }
    let existing_len = fs::metadata(&part_path).map_or(0, |m| m.len());

    {
        let mut guard = jobs.lock().unwrap();
        if let Some(j) = guard.iter_mut().find(|j| j.id == id) {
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
            let mut g = jobs.lock().unwrap();
            if let Some(j) = g.iter_mut().find(|j| j.id == id) {
                j.status = DownloadStatus::Failed;
                j.error = Some(format!("HTTP {}", r.status()));
            }
            return;
        }
        Err(e) => {
            let mut g = jobs.lock().unwrap();
            if let Some(j) = g.iter_mut().find(|j| j.id == id) {
                j.status = DownloadStatus::Failed;
                j.error = Some(e.to_string());
            }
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
        let mut g = jobs.lock().unwrap();
        if let Some(j) = g.iter_mut().find(|j| j.id == id) {
            j.status = DownloadStatus::Failed;
            j.error = Some("failed to open destination file".into());
        }
        return;
    };

    loop {
        if cancelled.load(Ordering::Acquire) {
            let _ = fs::remove_file(&part_path);
            return;
        }
        if paused.load(Ordering::Acquire) {
            return;
        }
        match resp.chunk().await {
            Ok(Some(chunk)) => {
                if let Err(e) = file.write_all(&chunk) {
                    let mut g = jobs.lock().unwrap();
                    if let Some(j) = g.iter_mut().find(|j| j.id == id) {
                        j.status = DownloadStatus::Failed;
                        j.error = Some(e.to_string());
                    }
                    return;
                }
                let mut g = jobs.lock().unwrap();
                if let Some(j) = g.iter_mut().find(|j| j.id == id) {
                    j.downloaded_bytes += chunk.len() as u64;
                }
            }
            Ok(None) => break,
            Err(e) => {
                let mut g = jobs.lock().unwrap();
                if let Some(j) = g.iter_mut().find(|j| j.id == id) {
                    j.status = DownloadStatus::Failed;
                    j.error = Some(e.to_string());
                }
                return;
            }
        }
    }
    drop(file);

    if verify && let Some(exp) = &job.expected_sha256 {
        let mut hasher = Sha256::new();
        if let Ok(bytes) = fs::read(&part_path) {
            hasher.update(&bytes);
            let actual = hex::encode(hasher.finalize());
            if !actual.eq_ignore_ascii_case(exp) {
                let mut g = jobs.lock().unwrap();
                if let Some(j) = g.iter_mut().find(|j| j.id == id) {
                    j.status = DownloadStatus::Failed;
                    j.error = Some("SHA-256 verification mismatch".into());
                }
                return;
            }
        }
    }

    if let Err(e) = fs::rename(&part_path, &job.dest_path) {
        let mut g = jobs.lock().unwrap();
        if let Some(j) = g.iter_mut().find(|j| j.id == id) {
            j.status = DownloadStatus::Failed;
            j.error = Some(e.to_string());
        }
        return;
    }

    let mut g = jobs.lock().unwrap();
    if let Some(j) = g.iter_mut().find(|j| j.id == id) {
        j.status = DownloadStatus::Completed;
    }
}
