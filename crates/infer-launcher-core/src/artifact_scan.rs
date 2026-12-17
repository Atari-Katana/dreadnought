//! Filesystem scanner discovering `.infer`/`.infernix`/`.ninfer` models, drafters, ngram volumes,
//! PEFT LoRA adapters, and ablation sidecars (`src/launcher/artifact_scan.cpp`).

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

use infer_artifact::reader::ArtifactReader;

use crate::auth::sha256_hex;
use crate::store::now_ms;
use crate::types::{ArtifactEntry, ArtifactKind, FsEntry, FsListing};

pub fn scan_artifact_dirs(dirs: &[String], max_depth: u32) -> (Vec<ArtifactEntry>, Vec<String>) {
    let mut entries = Vec::new();
    let mut warnings = Vec::new();
    let mut seen_paths = BTreeSet::new();

    for raw in dirs {
        let p = Path::new(raw);
        if !p.exists() {
            warnings.push(format!("model dir not found: {raw}"));
            continue;
        }
        walk_dir(
            p,
            0,
            max_depth,
            &mut seen_paths,
            &mut entries,
            &mut warnings,
        );
    }

    entries.sort_by(|a, b| a.name.to_lowercase().cmp(&b.name.to_lowercase()));
    (entries, warnings)
}

fn walk_dir(
    dir: &Path,
    depth: u32,
    max_depth: u32,
    seen: &mut BTreeSet<PathBuf>,
    out: &mut Vec<ArtifactEntry>,
    warnings: &mut Vec<String>,
) {
    let Ok(rd) = fs::read_dir(dir) else {
        warnings.push(format!("cannot read directory: {}", dir.display()));
        return;
    };
    let mut items: Vec<PathBuf> = rd.filter_map(Result::ok).map(|e| e.path()).collect();
    items.sort();

    // Check if directory itself is a PEFT LoRA adapter folder.
    let cfg_json = dir.join("adapter_config.json");
    let weights_st = dir.join("adapter_model.safetensors");
    if cfg_json.is_file() && weights_st.is_file() && seen.insert(dir.to_path_buf()) {
        let size = fs::metadata(&weights_st).map_or(0, |m| m.len());
        let name = dir
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("adapter")
            .to_owned();
        let key = sha256_hex(dir.to_string_lossy().as_bytes())[..32].to_owned();
        out.push(ArtifactEntry {
            key,
            path: dir.to_string_lossy().into_owned(),
            name,
            size_bytes: size,
            arch: None,
            family: "adapter".into(),
            kind: ArtifactKind::Adapter,
            has_tokenizer: false,
            has_vision: false,
            vocab_size: None,
            max_position_embeddings: None,
        });
    }

    for path in items {
        let Some(fname) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if fname.starts_with('.') {
            continue;
        }
        if path.is_dir() {
            if depth < max_depth {
                walk_dir(&path, depth + 1, max_depth, seen, out, warnings);
            }
            continue;
        }
        if !path.is_file() {
            continue;
        }
        let lower = fname.to_ascii_lowercase();
        if lower.ends_with(".infer") || lower.ends_with(".infernix") || lower.ends_with(".ninfer") {
            if is_secondary_shard(&lower) {
                continue;
            }
            if !seen.insert(path.clone()) {
                continue;
            }
            if let Some(ent) = inspect_infer_file(&path) {
                out.push(ent);
            }
        } else if lower.ends_with(".ngram") && seen.insert(path.clone()) {
            let size = fs::metadata(&path).map_or(0, |m| m.len());
            out.push(ArtifactEntry {
                key: sha256_hex(path.to_string_lossy().as_bytes())[..32].to_owned(),
                path: path.to_string_lossy().into_owned(),
                name: fname.to_owned(),
                size_bytes: size,
                arch: None,
                family: "ngram".into(),
                kind: ArtifactKind::Ngram,
                has_tokenizer: false,
                has_vision: false,
                vocab_size: None,
                max_position_embeddings: None,
            });
        } else if (fname == "sidecar.safetensors" || lower.ends_with(".ablate.safetensors"))
            && seen.insert(path.clone())
        {
            let size = fs::metadata(&path).map_or(0, |m| m.len());
            out.push(ArtifactEntry {
                key: sha256_hex(path.to_string_lossy().as_bytes())[..32].to_owned(),
                path: path.to_string_lossy().into_owned(),
                name: fname.to_owned(),
                size_bytes: size,
                arch: None,
                family: "sidecar".into(),
                kind: ArtifactKind::Sidecar,
                has_tokenizer: false,
                has_vision: false,
                vocab_size: None,
                max_position_embeddings: None,
            });
        }
    }
}

fn is_secondary_shard(lower_name: &str) -> bool {
    let stem = lower_name
        .strip_suffix(".infer")
        .or_else(|| lower_name.strip_suffix(".infernix"))
        .or_else(|| lower_name.strip_suffix(".ninfer"))
        .unwrap_or(lower_name);
    let Some(idx) = stem.rfind("-of-") else {
        return false;
    };
    if idx < 6 || stem.as_bytes()[idx - 6] != b'-' {
        return false;
    }
    let part = &stem[idx - 5..idx];
    let total = &stem[idx + 4..];
    part.len() == 5
        && part.bytes().all(|b| b.is_ascii_digit())
        && !total.is_empty()
        && total.bytes().all(|b| b.is_ascii_digit())
        && part != "00001"
}

pub fn inspect_infer_file(path: &Path) -> Option<ArtifactEntry> {
    let reader = ArtifactReader::open(path).ok()?;
    let dir = reader.directory();
    let mut total_size: u64 = fs::metadata(path).map_or(0, |m| m.len());
    let base_dir = path.parent().unwrap_or_else(|| Path::new("."));
    for f in &dir.files {
        if let Some(rel) = &f.path
            && let Ok(m) = fs::metadata(base_dir.join(rel))
        {
            total_size += m.len();
        }
    }

    let text_cfg = dir.components.get("text").map(|c| &c.config);
    let arch = text_cfg
        .and_then(|c| c.get("architectures"))
        .and_then(|a| a.as_array())
        .and_then(|a| a.first())
        .and_then(|v| v.as_str())
        .map(str::to_owned);
    let vocab_size = text_cfg
        .and_then(|c| c.get("vocab_size"))
        .and_then(|v| v.as_u64())
        .map(|n| n as usize);
    let max_pos = text_cfg
        .and_then(|c| c.get("max_position_embeddings"))
        .and_then(|v| v.as_u64())
        .map(|n| n as u32);

    let has_tokenizer = dir
        .objects
        .iter()
        .any(|o| o.id().contains("tokenizer") && !o.id().contains("config"));
    let has_vision = dir.components.contains_key("vision");

    let name = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("model")
        .to_owned();
    let family = infer_family(arch.as_deref(), &name);
    let is_drafter = dir.components.contains_key("drafter")
        || name.to_ascii_lowercase().contains("dflash")
        || name.to_ascii_lowercase().contains("dspark");
    let kind = if is_drafter && !dir.components.contains_key("text") {
        ArtifactKind::Drafter
    } else {
        ArtifactKind::Model
    };

    Some(ArtifactEntry {
        key: sha256_hex(path.to_string_lossy().as_bytes())[..32].to_owned(),
        path: path.to_string_lossy().into_owned(),
        name,
        size_bytes: total_size,
        arch,
        family,
        kind,
        has_tokenizer,
        has_vision,
        vocab_size,
        max_position_embeddings: max_pos,
    })
}

fn infer_family(arch: Option<&str>, name: &str) -> String {
    let lower = name.to_ascii_lowercase();
    if lower.contains("qwen3.8") {
        return "qwen3.8-27b".into();
    }
    if lower.contains("qwen3.6") {
        if lower.contains("27b") {
            return "qwen3.6-27b".into();
        }
        if lower.contains("35b") {
            return "qwen3.6-35b-a3b".into();
        }
        return "qwen3.6".into();
    }
    if let Some(a) = arch {
        if a.contains("Inkling2") || lower.contains("inkling") {
            return "inkling2-mini".into();
        }
        if a.contains("Qwen4") {
            return "qwen4-35b-a3b".into();
        }
        if a.contains("Qwen3_5Moe") {
            return "qwen3.5-122b-a10b".into();
        }
        if a.contains("Qwen3_5") {
            return "qwen3.5".into();
        }
    }
    if lower.contains("inkling") {
        "inkling2-mini".into()
    } else if lower.contains("qwen4") {
        "qwen4-35b-a3b".into()
    } else if lower.contains("qwen3.8") {
        "qwen3.8-27b".into()
    } else if lower.contains("qwen3.5") {
        "qwen3.5".into()
    } else {
        "unknown".into()
    }
}

pub fn list_directory(path_str: &str, include_files: bool) -> FsListing {
    if path_str.trim().is_empty() {
        let mut entries = Vec::new();
        #[cfg(windows)]
        {
            for letter in b'A'..=b'Z' {
                let drive = format!("{}:\\", letter as char);
                if Path::new(&drive).exists() {
                    entries.push(FsEntry {
                        name: drive.clone(),
                        path: drive,
                        kind: "drive".into(),
                        size_bytes: None,
                    });
                }
            }
        }
        #[cfg(not(windows))]
        {
            entries.push(FsEntry {
                name: "/".into(),
                path: "/".into(),
                kind: "drive".into(),
                size_bytes: None,
            });
        }
        if let Some(home) = std::env::var("HOME")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .or_else(|| {
                std::env::var("USERPROFILE")
                    .ok()
                    .filter(|s| !s.trim().is_empty())
            })
            .or_else(|| {
                std::env::var("LOCALAPPDATA")
                    .ok()
                    .filter(|s| !s.trim().is_empty())
            })
        {
            entries.push(FsEntry {
                name: format!("~ ({home})"),
                path: home,
                kind: "dir".into(),
                size_bytes: None,
            });
        }
        return FsListing {
            path: String::new(),
            parent: String::new(),
            entries,
            error: None,
        };
    }

    let path = Path::new(path_str);
    let parent = path
        .parent()
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_default();
    let rd = match fs::read_dir(path) {
        Ok(r) => r,
        Err(e) => {
            return FsListing {
                path: path_str.into(),
                parent,
                entries: Vec::new(),
                error: Some(e.to_string()),
            };
        }
    };

    let mut dirs = Vec::new();
    let mut files = Vec::new();
    for item in rd.filter_map(Result::ok) {
        let p = item.path();
        let Some(name) = p.file_name().and_then(|n| n.to_str()).map(str::to_owned) else {
            continue;
        };
        if name.starts_with('.') {
            continue;
        }
        if p.is_dir() {
            dirs.push(FsEntry {
                name,
                path: p.to_string_lossy().into_owned(),
                kind: "dir".into(),
                size_bytes: None,
            });
        } else if include_files && p.is_file() {
            let sz = fs::metadata(&p).map_or(0, |m| m.len());
            files.push(FsEntry {
                name,
                path: p.to_string_lossy().into_owned(),
                kind: "file".into(),
                size_bytes: Some(sz),
            });
        }
    }
    dirs.sort_by(|a, b| a.name.to_lowercase().cmp(&b.name.to_lowercase()));
    files.sort_by(|a, b| a.name.to_lowercase().cmp(&b.name.to_lowercase()));
    dirs.extend(files);
    FsListing {
        path: path_str.into(),
        parent,
        entries: dirs,
        error: None,
    }
}

pub fn default_download_dir(data_dir: &Path) -> String {
    let _ = now_ms();
    data_dir.join("models").to_string_lossy().into_owned()
}
