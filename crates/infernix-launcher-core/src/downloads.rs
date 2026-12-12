//! Resumable HTTP downloader manager with pause/resume/cancel controls.

use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use tokio::sync::{Mutex as AsyncMutex, Notify, Semaphore};

use crate::auth::sha256_hex;
use crate::download_worker::{
    ActiveJobControl, run_download_job, validate_base_url, validate_relative_file,
};
use crate::error::{LauncherError, LauncherResult};
use crate::hf_hub::{hf_resolve_url, valid_repo_id};
use crate::store::now_ms;
use crate::types::{DownloadJob, DownloadRequest, DownloadStatus};

pub struct DownloadManager {
    client: reqwest::Client,
    jobs: Arc<Mutex<Vec<DownloadJob>>>,
    controls: Arc<Mutex<HashMap<String, ActiveJobControl>>>,
    io_locks: Arc<Mutex<HashMap<String, Arc<AsyncMutex<()>>>>>,
    semaphore: Arc<Semaphore>,
    next_gen: AtomicU64,
}

impl DownloadManager {
    pub fn new(client: reqwest::Client) -> Self {
        let permits = infernix_core::tuning::active_tuning()
            .launcher
            .download_connections
            .max(1) as usize;
        Self {
            client,
            jobs: Arc::new(Mutex::new(Vec::new())),
            controls: Arc::new(Mutex::new(HashMap::new())),
            io_locks: Arc::new(Mutex::new(HashMap::new())),
            semaphore: Arc::new(Semaphore::new(permits)),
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
        let mut to_spawn = Vec::new();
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
            let io_lock = self.get_or_create_io_lock(&id);
            let ctrl = self.new_control(io_lock);
            {
                let mut jobs = self.jobs.lock().unwrap();
                let mut controls = self.controls.lock().unwrap();
                jobs.push(job.clone());
                controls.insert(id.clone(), ctrl.clone());
            }
            to_spawn.push((id, ctrl));
            added.push(job);
        }
        for (id, ctrl) in to_spawn {
            self.spawn_worker(id, ctrl, hf_token.clone(), verify);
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
        let io_lock = self.get_or_create_io_lock(id);
        let spawn_ctrl = {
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
                let ctrl = self.new_control(io_lock);
                self.controls
                    .lock()
                    .unwrap()
                    .insert(id.to_owned(), ctrl.clone());
                Some(ctrl)
            } else {
                None
            }
        };
        if let Some(ctrl) = spawn_ctrl {
            self.spawn_worker(id.to_owned(), ctrl, hf_token, verify);
        }
        Ok(())
    }

    pub fn remove(&self, id: &str) {
        {
            let mut jobs = self.jobs.lock().unwrap();
            let mut controls = self.controls.lock().unwrap();
            if let Some(c) = controls.remove(id) {
                c.cancelled.store(true, Ordering::Release);
                c.notify.notify_waiters();
            }
            jobs.retain(|j| j.id != id);
        }
        self.io_locks.lock().unwrap().remove(id);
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

    fn get_or_create_io_lock(&self, id: &str) -> Arc<AsyncMutex<()>> {
        self.io_locks
            .lock()
            .unwrap()
            .entry(id.to_owned())
            .or_insert_with(|| Arc::new(AsyncMutex::new(())))
            .clone()
    }

    fn new_control(&self, io_lock: Arc<AsyncMutex<()>>) -> ActiveJobControl {
        ActiveJobControl {
            generation: self.next_gen.fetch_add(1, Ordering::Relaxed),
            paused: Arc::new(AtomicBool::new(false)),
            cancelled: Arc::new(AtomicBool::new(false)),
            notify: Arc::new(Notify::new()),
            io_lock,
        }
    }

    fn spawn_worker(&self, id: String, ctrl: ActiveJobControl, hf_token: String, verify: bool) {
        let client = self.client.clone();
        let jobs = Arc::clone(&self.jobs);
        let controls = Arc::clone(&self.controls);
        let semaphore = Arc::clone(&self.semaphore);
        tokio::spawn(async move {
            let Ok(_permit) = semaphore.acquire_owned().await else {
                return;
            };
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
