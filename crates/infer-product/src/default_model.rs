//! Shared default model resolution (`Qwen3.5-9B`) across CLI, server, perplexity, and launcher.

use std::path::{Path, PathBuf};

pub const DEFAULT_MODEL_NAME: &str = "Qwen3.5-9B";
pub const DEFAULT_MODEL_FILENAME: &str = "Qwen3.5-9B-nvfp4.infer";
pub const DEFAULT_MODEL_LEGACY_FILENAME: &str = "Qwen3.5-9B-nvfp4.infernix";
pub const DEFAULT_MODEL_SUBDIR: &str = "Qwen3.5-9B";
pub const DEFAULT_MODEL_ENV: &str = "INFER_DEFAULT_MODEL";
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

fn find_in_models_dir(models_dir: &Path) -> Option<PathBuf> {
    for filename in [DEFAULT_MODEL_FILENAME, DEFAULT_MODEL_LEGACY_FILENAME] {
        let flat = models_dir.join(filename);
        if flat.is_file() {
            return Some(flat);
        }
        let nested = models_dir.join(DEFAULT_MODEL_SUBDIR).join(filename);
        if nested.is_file() {
            return Some(nested);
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

    if let Some(dir) = cwd
        && let Some(found) = find_in_models_dir(&dir.join("models"))
    {
        return Some(found);
    }

    if let Some(exe_path) = exe {
        let mut cur = exe_path.parent();
        for _ in 0..4 {
            let Some(parent) = cur else {
                break;
            };
            if let Some(found) = find_in_models_dir(&parent.join("models")) {
                return Some(found);
            }
            cur = parent.parent();
        }
    }

    if let Some(home_dir) = home {
        if let Some(found) = find_in_models_dir(&home_dir.join("models")) {
            return Some(found);
        }
        if let Some(found) = find_in_models_dir(&home_dir.join(".infer-launcher").join("models"))
        {
            return Some(found);
        }
    }

    None
}

/// Resolves the default `Qwen3.5-9B-nvfp4.infer` (or legacy `.infernix`) artifact path if present or overridden.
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

/// Loads and installs a tuning profile from `--tuning-profile` (if passed) or the default profile path.
pub fn init_tuning_from_args(args: &[String]) -> crate::error::ProductResult<()> {
    let mut explicit: Option<PathBuf> = None;
    let mut i = 0usize;
    while i < args.len() {
        if args[i] == "--tuning-profile" {
            if let Some(val) = args.get(i + 1) {
                explicit = Some(PathBuf::from(val));
            }
            i += 2;
        } else if let Some(val) = args[i].strip_prefix("--tuning-profile=") {
            explicit = Some(PathBuf::from(val));
            i += 1;
        } else {
            i += 1;
        }
    }
    infer_core::tuning::load_and_install_default_profile(explicit.as_deref())
        .map_err(|e| crate::error::ProductError::InvalidArgument(e.to_string()))?;
    Ok(())
}

/// Returns the formatted CLI help text for `infer`.
pub fn cli_usage_text(argv0: &str) -> String {
    format!(
        "usage: {argv0} [<model.infer>] [options]\n\
         default model: {DEFAULT_MODEL_FILENAME} (or set {DEFAULT_MODEL_ENV})\n\
         options: --config FILE, --prompt TEXT, --messages JSON, --max-new N,\n\
         --max-context N|auto, --kv-capacity N|auto, --kv-dtype DTYPE, --logits-dtype fp32|bf16,\n\
         --prefill-chunk N, --device N, --spec NAME|auto, --draft-tokens N|auto,\n\
         --ngram-draft-tokens N, --lora DIR, --ablate FILE, --dynamic-ablation on|off,\n\
         --grammar FILE, --json-schema FILE, --regex PAT, --choice STR, --json-object,\n\
         --temperature F, --top-k N, --top-p F, --min-p F, --presence-penalty F,\n\
         --frequency-penalty F, --seed N, --greedy,\n\
         --stop-token-id N, --stop-string S, --fast-path NAME, --no-fast-path NAME,\n\
         --tuning-profile FILE, --reproducible, --raw-output, --print-token-ids, --log-colours on|off, --help",
    )
}
