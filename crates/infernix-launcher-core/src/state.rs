//! Central `LauncherApp` state coordinator: library scan, config CRUD, load/switch lock, watchdog.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use tokio::sync::broadcast;

use crate::ablation_updates::AblationRunner;
use crate::args::strip_managed_flags;
use crate::artifact_scan::{default_download_dir, scan_artifact_dirs};
use crate::auth::{SessionStore, create_api_key, sha256_hex};
use crate::downloads::DownloadManager;
use crate::error::{LauncherError, LauncherResult};
use crate::store::{DataDirLock, LauncherStore, now_ms};
use crate::supervisor::Supervisor;
use crate::telemetry::TelemetryCollector;
use crate::types::{
    ApiKeyScope, ArtifactEntry, ArtifactKind, CreatedApiKey, EventEntry, InstanceSnapshot,
    InstanceStatus, LibrarySnapshot, ModelConfig, ProxyActivityEntry, ReleaseInfo, Settings,
    SettingsPatch,
};

#[derive(Debug, Clone)]
pub struct LauncherOptions {
    pub data_dir: PathBuf,
    pub host: Option<String>,
    pub port: Option<u16>,
    pub serve_executable: Option<PathBuf>,
    pub ui_dir: Option<PathBuf>,
    pub ablate_tool: Option<PathBuf>,
    pub open_browser: bool,
    pub version: String,
}

pub struct LauncherApp {
    pub opts: LauncherOptions,
    pub _lock: DataDirLock,
    pub store: Mutex<LauncherStore>,
    pub library: Mutex<LibrarySnapshot>,
    pub supervisor: Supervisor,
    pub telemetry: Mutex<TelemetryCollector>,
    pub downloads: DownloadManager,
    pub ablation: AblationRunner,
    pub sessions: SessionStore,
    pub http_client: reqwest::Client,
    pub release: Mutex<ReleaseInfo>,
    pub activity: Mutex<VecDeque<ProxyActivityEntry>>,
    pub events_tx: broadcast::Sender<String>,
    pub skip_autoload: AtomicBool,
    switch_lock: tokio::sync::Mutex<()>,
    ui_html: Option<String>,
}

impl LauncherApp {
    pub fn open(
        opts: LauncherOptions,
        embedded_ui_html: Option<String>,
    ) -> LauncherResult<Arc<Self>> {
        let lock = DataDirLock::acquire(&opts.data_dir)?;
        let mut store = LauncherStore::open(opts.data_dir.clone())?;
        if store.config.settings.download_dir.is_empty() {
            store.config.settings.download_dir = default_download_dir(&opts.data_dir);
            let _ = store.save_config();
        }
        let lt = &infernix_core::tuning::active_tuning().launcher;
        let http_client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(lt.http_connect_timeout_secs.max(1)))
            .build()?;
        let (events_tx, _) = broadcast::channel(256);

        let release = ReleaseInfo {
            current_version: opts.version.clone(),
            latest_version: None,
            release_url: None,
            update_available: false,
            checked_at: None,
            error: None,
        };
        let mut telemetry = TelemetryCollector::new();
        telemetry.sample_now();

        let app = Arc::new(Self {
            ablation: AblationRunner::new(opts.ablate_tool.clone()),
            opts,
            _lock: lock,
            store: Mutex::new(store),
            library: Mutex::new(LibrarySnapshot::default()),
            supervisor: Supervisor::new(http_client.clone()),
            telemetry: Mutex::new(telemetry),
            downloads: DownloadManager::new(http_client.clone()),
            sessions: SessionStore::default(),
            http_client,
            release: Mutex::new(release),
            activity: Mutex::new(VecDeque::with_capacity(
                infernix_core::tuning::active_tuning().launcher.activity_cap,
            )),
            events_tx,
            skip_autoload: AtomicBool::new(false),
            switch_lock: tokio::sync::Mutex::new(()),
            ui_html: embedded_ui_html,
        });
        app.rescan_library();
        Ok(app)
    }

    pub fn effective_host(&self) -> String {
        self.opts
            .host
            .clone()
            .unwrap_or_else(|| self.store.lock().unwrap().config.settings.host.clone())
    }

    pub fn effective_port(&self) -> u16 {
        self.opts
            .port
            .unwrap_or_else(|| self.store.lock().unwrap().config.settings.port)
    }

    pub fn resolve_serve_executable(&self) -> LauncherResult<PathBuf> {
        if let Some(p) = &self.opts.serve_executable {
            return Ok(p.clone());
        }
        let configured = self
            .store
            .lock()
            .unwrap()
            .config
            .settings
            .serve_executable
            .clone();
        if !configured.is_empty() {
            return Ok(PathBuf::from(configured));
        }
        let exe_name = format!("infernix-serve{}", std::env::consts::EXE_SUFFIX);
        if let Ok(exe) = std::env::current_exe()
            && let Some(dir) = exe.parent()
        {
            let sibling = dir.join(&exe_name);
            if sibling.is_file() {
                return Ok(sibling);
            }
        }
        Ok(PathBuf::from(exe_name))
    }

    pub fn ui_index_html(&self) -> Option<String> {
        if let Some(dir) = &self.opts.ui_dir {
            let idx = dir.join("index.html");
            if let Ok(html) = std::fs::read_to_string(idx) {
                return Some(html);
            }
        }
        self.ui_html.clone()
    }

    pub fn emit_event(&self, kind: &str, message: impl Into<String>) -> EventEntry {
        let entry = self.store.lock().unwrap().append_event(kind, message);
        let _ = self
            .events_tx
            .send(serde_json::to_string(&entry).unwrap_or_default());
        entry
    }

    pub fn rescan_library(&self) -> LibrarySnapshot {
        let (dirs, depth, saved_configs) = {
            let st = self.store.lock().unwrap();
            (
                st.config.settings.model_dirs.clone(),
                st.config.settings.scan_depth,
                st.config.model_configs.clone(),
            )
        };
        let (artifacts, warnings) = scan_artifact_dirs(&dirs, depth);

        let mut merged_configs = saved_configs;
        let mut added = false;
        for art in &artifacts {
            if art.kind != ArtifactKind::Model {
                continue;
            }
            if !merged_configs.iter().any(|c| c.artifact_key == art.key) {
                merged_configs.push(ModelConfig {
                    id: art.key.clone(),
                    artifact_key: art.key.clone(),
                    name: art.name.clone(),
                    alias: None,
                    args: Vec::new(),
                    env: Vec::new(),
                    updated_at: now_ms(),
                });
                added = true;
            }
        }
        if added {
            let mut st = self.store.lock().unwrap();
            st.config.model_configs = merged_configs.clone();
            let _ = st.save_config();
        }

        let snap = LibrarySnapshot {
            artifacts,
            configs: merged_configs,
            scanned_at: now_ms(),
            warnings,
        };
        *self.library.lock().unwrap() = snap.clone();
        snap
    }

    pub fn update_settings(&self, patch: SettingsPatch) -> LauncherResult<Settings> {
        let (rescan_needed, updated) = {
            let mut st = self.store.lock().unwrap();
            let rescan =
                crate::settings_patch::apply_settings_patch(&mut st.config.settings, patch);
            let cloned = st.config.settings.clone();
            st.save_config()?;
            (rescan, cloned)
        };
        if rescan_needed {
            self.rescan_library();
        }
        self.emit_event("settings", "updated launcher settings");
        Ok(updated)
    }

    pub fn create_key(&self, name: String, scope: ApiKeyScope) -> LauncherResult<CreatedApiKey> {
        let mut st = self.store.lock().unwrap();
        let seq = st.config.api_keys.len() as u64 + 1;
        let (rec, created) = create_api_key(name, scope, seq);
        st.config.api_keys.push(rec);
        st.save_config()?;
        drop(st);
        self.emit_event(
            "auth",
            format!("created {} API key '{}'", created.prefix, created.name),
        );
        Ok(created)
    }

    pub fn find_config_and_artifact(
        &self,
        config_id: &str,
    ) -> LauncherResult<(ModelConfig, ArtifactEntry)> {
        let lib = self.library.lock().unwrap();
        let cfg = lib
            .configs
            .iter()
            .find(|c| c.id == config_id)
            .cloned()
            .ok_or_else(|| {
                LauncherError::NotFound(format!("model config '{config_id}' not found"))
            })?;
        let art = lib
            .artifacts
            .iter()
            .find(|a| a.key == cfg.artifact_key)
            .cloned()
            .ok_or_else(|| {
                LauncherError::NotFound(format!(
                    "artifact '{}' not in scanned library",
                    cfg.artifact_key
                ))
            })?;
        Ok((cfg, art))
    }

    pub fn save_model_config(
        &self,
        config_id: &str,
        name: Option<String>,
        alias: Option<Option<String>>,
        args: Option<Vec<String>>,
        env: Option<Vec<crate::types::EnvVar>>,
    ) -> LauncherResult<ModelConfig> {
        let mut st = self.store.lock().unwrap();
        let cfg = st
            .config
            .model_configs
            .iter_mut()
            .find(|c| c.id == config_id)
            .ok_or_else(|| LauncherError::NotFound(format!("config '{config_id}' not found")))?;
        if let Some(n) = name {
            cfg.name = n;
        }
        if let Some(a) = alias {
            cfg.alias = a;
        }
        if let Some(mut new_args) = args {
            strip_managed_flags(&mut new_args);
            cfg.args = new_args;
        }
        if let Some(e) = env {
            cfg.env = e;
        }
        cfg.updated_at = now_ms();
        let updated = cfg.clone();
        st.save_config()?;
        drop(st);
        self.rescan_library();
        Ok(updated)
    }

    pub fn create_config_variant(
        &self,
        artifact_key: &str,
        name: String,
        alias: Option<String>,
        args: Option<Vec<String>>,
    ) -> LauncherResult<ModelConfig> {
        let mut st = self.store.lock().unwrap();
        if !self
            .library
            .lock()
            .unwrap()
            .artifacts
            .iter()
            .any(|a| a.key == artifact_key)
        {
            return Err(LauncherError::NotFound(format!(
                "artifact '{artifact_key}' not found"
            )));
        }
        let suffix = &sha256_hex(format!("{artifact_key}:{name}:{}", now_ms()).as_bytes())[..8];
        let mut clean_args = args.unwrap_or_default();
        strip_managed_flags(&mut clean_args);
        let cfg = ModelConfig {
            id: format!("{artifact_key}@{suffix}"),
            artifact_key: artifact_key.to_owned(),
            name,
            alias,
            args: clean_args,
            env: Vec::new(),
            updated_at: now_ms(),
        };
        st.config.model_configs.push(cfg.clone());
        st.save_config()?;
        drop(st);
        self.rescan_library();
        Ok(cfg)
    }

    pub async fn load_model(&self, config_id: &str) -> LauncherResult<InstanceSnapshot> {
        let _guard = self.switch_lock.lock().await;
        let current = self.supervisor.snapshot();
        if current.status == InstanceStatus::Ready
            && current.config_id.as_deref() == Some(config_id)
        {
            return Ok(current);
        }
        let (cfg, art) = self.find_config_and_artifact(config_id)?;
        let exe = self.resolve_serve_executable()?;
        let (port, load_to, stop_to, persist_prefix, cache_dir) = {
            let st = self.store.lock().unwrap();
            (
                st.config.settings.child_port,
                st.config.settings.load_timeout_s,
                st.config.settings.stop_timeout_s,
                st.config.settings.persist_prefix_cache,
                st.data_dir.join("prefix_cache"),
            )
        };
        if persist_prefix {
            let _ = std::fs::create_dir_all(&cache_dir);
        }
        self.emit_event("model", format!("loading '{}' ({})", cfg.name, cfg.id));
        let res = self
            .supervisor
            .start_model(
                &exe,
                &cfg,
                &art,
                port,
                load_to,
                stop_to,
                persist_prefix.then_some(cache_dir.as_path()),
            )
            .await;
        match &res {
            Ok(inst) => {
                self.emit_event(
                    "model",
                    format!(
                        "model '{}' ready on 127.0.0.1:{}",
                        cfg.name,
                        inst.port.unwrap_or(0)
                    ),
                );
            }
            Err(e) => {
                self.emit_event("error", format!("failed to load '{}': {e}", cfg.name));
            }
        }
        res
    }

    pub async fn unload_model(&self) {
        let _guard = self.switch_lock.lock().await;
        let stop_to = self.store.lock().unwrap().config.settings.stop_timeout_s;
        self.supervisor.stop_model(stop_to).await;
        self.emit_event("model", "unloaded active model");
    }

    pub async fn watchdog_step(&self) {
        let (wd, restart, idle_min) = {
            let st = self.store.lock().unwrap();
            (
                st.config.settings.watchdog,
                st.config.settings.restart_on_failure,
                st.config.settings.idle_unload_min,
            )
        };
        let snap = self.supervisor.snapshot();
        if snap.status == InstanceStatus::Ready {
            if let Some(code) = self.supervisor.poll_child_exit().await {
                self.emit_event(
                    "watchdog",
                    format!("infernix-serve exited unexpectedly ({code:?})"),
                );
                if wd
                    && restart
                    && self.supervisor.can_restart_and_record()
                    && let Some(cfg_id) = snap.config_id
                {
                    let _ = self.load_model(&cfg_id).await;
                } else {
                    self.supervisor.stop_model(2).await;
                }
                return;
            }
            if idle_min > 0
                && let Some(last) = snap.last_activity_at
                && now_ms().saturating_sub(last) >= u64::from(idle_min) * 60_000
            {
                self.emit_event("watchdog", "idle timeout reached; unloading model");
                self.unload_model().await;
            }
        }
        let _ = Path::new("");
    }

    pub async fn shutdown(&self) {
        self.downloads.pause_all();
        self.ablation.stop_run();
        self.unload_model().await;
    }
}
