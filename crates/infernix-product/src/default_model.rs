//! Shared default model resolution (`Qwen3.6-27B`) across CLI, server, perplexity, and launcher.

use std::path::{Path, PathBuf};

pub const DEFAULT_MODEL_NAME: &str = "Qwen3.6-27B";
pub const DEFAULT_MODEL_FILENAME: &str = "Qwen3.6-27B-nvfp4.infernix";
pub const DEFAULT_MODEL_ENV: &str = "INFERNIX_DEFAULT_MODEL";
pub const DEFAULT_QWEN36_27B_SERVE_ARGS: &[&str] = &[
    "--kv-dtype",
    "fp8",
    "--max-context",
    "4096",
    "--kv-capacity",
    "4096",
    "--prefill-chunk",
    "256",
];

fn user_home_dir() -> Option<PathBuf> {
    for var in ["HOME", "USERPROFILE", "LOCALAPPDATA"] {
        if let Ok(val) = std::env::var(var) {
            let trimmed = val.trim();
            if !trimmed.is_empty() {
                return Some(PathBuf::from(trimmed));
            }
        }
    }
    None
}

/// Pure resolver used both in production and isolated unit tests (avoiding global env mutation).
pub fn resolve_default_model_path_with(
    env_override: Option<&str>,
    cwd: Option<&Path>,
    exe: Option<&Path>,
    home: Option<&Path>,
) -> Option<PathBuf> {
    if let Some(raw) = env_override {
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("none") {
            return None;
        }
        return Some(PathBuf::from(trimmed));
    }

    if let Some(dir) = cwd {
        let cand = dir.join("models").join(DEFAULT_MODEL_FILENAME);
        if cand.is_file() {
            return Some(cand);
        }
    }

    if let Some(exe_path) = exe {
        let mut cur = exe_path.parent();
        for _ in 0..4 {
            let Some(parent) = cur else {
                break;
            };
            let cand = parent.join("models").join(DEFAULT_MODEL_FILENAME);
            if cand.is_file() {
                return Some(cand);
            }
            cur = parent.parent();
        }
    }

    if let Some(home_dir) = home {
        let cand = home_dir
            .join(".infernix-launcher")
            .join("models")
            .join(DEFAULT_MODEL_FILENAME);
        if cand.is_file() {
            return Some(cand);
        }
    }

    None
}

/// Resolves the default `Qwen3.6-27B-nvfp4.infernix` artifact path if present or overridden.
pub fn resolve_default_model_path() -> Option<PathBuf> {
    let env_val = std::env::var(DEFAULT_MODEL_ENV).ok();
    let cwd = std::env::current_dir().ok();
    let exe = std::env::current_exe().ok();
    let home = user_home_dir();
    resolve_default_model_path_with(
        env_val.as_deref(),
        cwd.as_deref(),
        exe.as_deref(),
        home.as_deref(),
    )
}

/// Returns the parent directory of the resolved default model artifact, if any.
pub fn default_model_dir() -> Option<PathBuf> {
    resolve_default_model_path()?
        .parent()
        .map(Path::to_path_buf)
}
