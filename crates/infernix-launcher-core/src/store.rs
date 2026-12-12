//! Atomic persistent JSON store (`infernix-launcher.json`, chats, usage, events) & PID lockfile.

use std::collections::VecDeque;
use std::fs::{self, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::error::{LauncherError, LauncherResult};
use crate::types::{
    ApiKeyRecord, ChatRecord, ChatSummary, EventEntry, ModelConfig, Settings, UnixMs, UsageTotals,
};

pub fn now_ms() -> UnixMs {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64)
}

#[derive(Debug, Default, Serialize, Deserialize)]
pub struct LauncherConfigFile {
    pub settings: Settings,
    pub api_keys: Vec<ApiKeyRecord>,
    pub model_configs: Vec<ModelConfig>,
}

pub struct DataDirLock {
    lock_path: PathBuf,
}

impl DataDirLock {
    pub fn acquire(data_dir: &Path) -> LauncherResult<Self> {
        fs::create_dir_all(data_dir)?;
        let lock_path = data_dir.join("infernix-launcher.lock");
        let pid = std::process::id();
        if lock_path.exists()
            && let Ok(existing) = fs::read_to_string(&lock_path)
            && let Ok(other_pid) = existing.trim().parse::<u32>()
            && other_pid != pid
            && process_alive(other_pid)
        {
            return Err(LauncherError::Conflict(format!(
                "another infernix-launcher instance (pid {other_pid}) holds {}",
                lock_path.display()
            )));
        }
        let mut f = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&lock_path)?;
        writeln!(f, "{pid}")?;
        Ok(Self { lock_path })
    }
}

impl Drop for DataDirLock {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.lock_path);
    }
}

fn process_alive(pid: u32) -> bool {
    #[cfg(unix)]
    {
        let rc = unsafe { libc::kill(pid as libc::pid_t, 0) };
        if rc == 0 {
            return true;
        }
        std::io::Error::last_os_error().raw_os_error() == Some(libc::EPERM)
    }
    #[cfg(windows)]
    {
        const SYNCHRONIZE: u32 = 0x0010_0000;
        const PROCESS_QUERY_LIMITED_INFORMATION: u32 = 0x1000;
        const ERROR_ACCESS_DENIED: i32 = 5;
        const WAIT_TIMEOUT: u32 = 258;
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn OpenProcess(
                desired_access: u32,
                inherit_handle: i32,
                process_id: u32,
            ) -> *mut std::ffi::c_void;
            fn WaitForSingleObject(handle: *mut std::ffi::c_void, milliseconds: u32) -> u32;
            fn CloseHandle(object: *mut std::ffi::c_void) -> i32;
        }
        let handle =
            unsafe { OpenProcess(SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION, 0, pid) };
        if handle.is_null() {
            return std::io::Error::last_os_error().raw_os_error() == Some(ERROR_ACCESS_DENIED);
        }
        let wait_rc = unsafe { WaitForSingleObject(handle, 0) };
        unsafe { CloseHandle(handle) };
        wait_rc == WAIT_TIMEOUT
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = pid;
        false
    }
}

pub struct LauncherStore {
    pub data_dir: PathBuf,
    pub config: LauncherConfigFile,
    pub usage: UsageTotals,
    pub events: VecDeque<EventEntry>,
    next_event_seq: u64,
}

impl LauncherStore {
    pub fn open(data_dir: PathBuf) -> LauncherResult<Self> {
        fs::create_dir_all(&data_dir)?;
        fs::create_dir_all(data_dir.join("chats"))?;

        let cfg_path = data_dir.join("infernix-launcher.json");
        let config = if cfg_path.exists() {
            let s = fs::read_to_string(&cfg_path)?;
            serde_json::from_str(&s)?
        } else {
            let def = LauncherConfigFile::default();
            atomic_write_json(&cfg_path, &def)?;
            def
        };

        let usage_path = data_dir.join("usage.json");
        let usage = if usage_path.exists() {
            let s = fs::read_to_string(&usage_path)?;
            serde_json::from_str(&s).unwrap_or_default()
        } else {
            UsageTotals::default()
        };

        let mut events = VecDeque::with_capacity(512);
        let mut next_event_seq = 1u64;
        let ev_path = data_dir.join("events.jsonl");
        if ev_path.exists()
            && let Ok(f) = fs::File::open(&ev_path)
        {
            for line in BufReader::new(f).lines().map_while(Result::ok) {
                if let Ok(ev) = serde_json::from_str::<EventEntry>(&line) {
                    next_event_seq = next_event_seq.max(ev.seq + 1);
                    let cap = infernix_core::tuning::active_tuning()
                        .launcher
                        .event_store_cap
                        .max(1);
                    while events.len() >= cap {
                        events.pop_front();
                    }
                    events.push_back(ev);
                }
            }
        }

        Ok(Self {
            data_dir,
            config,
            usage,
            events,
            next_event_seq,
        })
    }

    pub fn save_config(&self) -> LauncherResult<()> {
        atomic_write_json(&self.data_dir.join("infernix-launcher.json"), &self.config)
    }

    pub fn save_usage(&self) -> LauncherResult<()> {
        atomic_write_json(&self.data_dir.join("usage.json"), &self.usage)
    }

    pub fn append_event(&mut self, kind: &str, message: impl Into<String>) -> EventEntry {
        let entry = EventEntry {
            seq: self.next_event_seq,
            t: now_ms(),
            kind: kind.to_owned(),
            message: message.into(),
        };
        self.next_event_seq += 1;
        let cap = infernix_core::tuning::active_tuning()
            .launcher
            .event_store_cap
            .max(1);
        while self.events.len() >= cap {
            self.events.pop_front();
        }
        self.events.push_back(entry.clone());
        let ev_path = self.event_log_path();
        if let Some(parent) = ev_path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(&ev_path)
            && let Ok(line) = serde_json::to_string(&entry)
        {
            let _ = writeln!(f, "{line}");
        }
        entry
    }

    pub fn event_log_path(&self) -> PathBuf {
        let dir = if self.config.settings.log_dir.is_empty() {
            self.data_dir.clone()
        } else {
            PathBuf::from(&self.config.settings.log_dir)
        };
        dir.join("events.jsonl")
    }

    pub fn record_usage(&mut self, model: &str, prompt_toks: u64, completion_toks: u64) {
        self.usage.total_requests += 1;
        self.usage.total_prompt_tokens += prompt_toks;
        self.usage.total_completion_tokens += completion_toks;
        let entry = self.usage.by_model.entry(model.to_owned()).or_default();
        entry.requests += 1;
        entry.prompt_tokens += prompt_toks;
        entry.completion_tokens += completion_toks;
        let _ = self.save_usage();
    }

    pub fn list_chats(&self) -> LauncherResult<Vec<ChatSummary>> {
        let mut out = Vec::new();
        let dir = self.data_dir.join("chats");
        for ent in fs::read_dir(&dir)? {
            let ent = ent?;
            let path = ent.path();
            if path.extension().and_then(|e| e.to_str()) != Some("json") {
                continue;
            }
            if let Ok(raw) = fs::read_to_string(&path)
                && let Ok(c) = serde_json::from_str::<ChatRecord>(&raw)
            {
                out.push(ChatSummary {
                    id: c.id,
                    title: c.title,
                    model: c.model,
                    updated_at: c.updated_at,
                    message_count: c.messages.len(),
                });
            }
        }
        out.sort_by(|a, b| b.updated_at.cmp(&a.updated_at));
        Ok(out)
    }

    pub fn get_chat(&self, id: &str) -> LauncherResult<ChatRecord> {
        validate_chat_id(id)?;
        let path = self.data_dir.join("chats").join(format!("{id}.json"));
        if !path.exists() {
            return Err(LauncherError::NotFound(format!("chat '{id}' not found")));
        }
        Ok(serde_json::from_str(&fs::read_to_string(path)?)?)
    }

    pub fn save_chat(&self, mut chat: ChatRecord) -> LauncherResult<ChatRecord> {
        validate_chat_id(&chat.id)?;
        if chat.updated_at == 0 {
            chat.updated_at = now_ms();
        }
        let path = self
            .data_dir
            .join("chats")
            .join(format!("{}.json", chat.id));
        atomic_write_json(&path, &chat)?;
        Ok(chat)
    }

    pub fn delete_chat(&self, id: &str) -> LauncherResult<bool> {
        validate_chat_id(id)?;
        let path = self.data_dir.join("chats").join(format!("{id}.json"));
        if !path.exists() {
            return Ok(false);
        }
        fs::remove_file(path)?;
        Ok(true)
    }
}

pub fn validate_chat_id(id: &str) -> LauncherResult<()> {
    let valid = !id.is_empty()
        && id.len() <= 64
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_');
    if !valid {
        return Err(LauncherError::InvalidRequest(format!(
            "invalid chat id '{id}'"
        )));
    }
    Ok(())
}

pub fn atomic_write_json<T: Serialize>(path: &Path, val: &T) -> LauncherResult<()> {
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent)?;
    let tmp = path.with_extension(format!("tmp.{}", std::process::id()));
    let data = serde_json::to_string_pretty(val)?;
    fs::write(&tmp, data)?;
    fs::rename(&tmp, path)?;
    Ok(())
}
