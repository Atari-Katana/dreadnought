//! Curated Infernix model catalog & live Hugging Face Hub repository inspection.

use serde::Serialize;

use crate::error::{LauncherError, LauncherResult};

#[derive(Debug, Clone, Serialize)]
pub struct CatalogEntry {
    pub id: &'static str,
    pub title: &'static str,
    pub repo: &'static str,
    pub family: &'static str,
    pub summary: &'static str,
}

pub fn builtin_catalog() -> Vec<CatalogEntry> {
    vec![
        CatalogEntry {
            id: "qwen3.5-9b",
            title: "Qwen 3.5 9B",
            repo: "Qwen/Qwen3.5-9B",
            family: "qwen3.5",
            summary: "Default 9B hybrid Gated DeltaNet + attention model (.infernix v3 NVFP4, fits fully in 16 GiB VRAM)",
        },
        CatalogEntry {
            id: "qwen3.8-27b",
            title: "Qwen 3.8 27B (NVFP4 QAD Exact)",
            repo: "wallawalla47/Qwen3.8-27B-NVIDIA-NVFP4-QAD-Infernix-Exact",
            family: "qwen3.8-27b",
            summary: "27B hybrid Gated DeltaNet + attention model (.infernix v3 NVFP4 QAD + MTP/DFlash2)",
        },
        CatalogEntry {
            id: "qwen3.5-27b",
            title: "Qwen 3.5 27B",
            repo: "Wallawalla47/Qwen3.5-27B-Infernix",
            family: "qwen3.5",
            summary: "27B Gated DeltaNet reasoning & coding model",
        },
        CatalogEntry {
            id: "qwen4-35b-a3b",
            title: "Qwen 4 35B-A3B",
            repo: "Wallawalla47/Qwen4-35B-A3B-Infernix",
            family: "qwen4-35b-a3b",
            summary: "Sparse Mixture-of-Experts with MTP speculative support",
        },
        CatalogEntry {
            id: "inkling2-mini",
            title: "Inkling 2 Mini",
            repo: "Wallawalla47/Inkling2-Mini-Infernix",
            family: "inkling2-mini",
            summary: "4-stage recurrent looped transformer with sliding window KV",
        },
    ]
}

#[derive(Debug, Clone, Serialize)]
pub struct HfFile {
    pub path: String,
    pub size: u64,
    pub sha256: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct HfListing {
    pub repo: String,
    pub revision: String,
    pub files: Vec<HfFile>,
}

pub fn valid_repo_id(repo: &str) -> bool {
    let Some((owner, name)) = repo.split_once('/') else {
        return false;
    };
    let valid_part = |p: &str| {
        !p.is_empty()
            && p.bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
    };
    valid_part(owner) && valid_part(name) && !name.contains('/')
}

pub fn hf_resolve_url(repo: &str, revision: &str, path: &str) -> String {
    let rev = if revision.is_empty() {
        "main"
    } else {
        revision
    };
    format!("https://huggingface.co/{repo}/resolve/{rev}/{path}")
}

pub async fn hf_list_files(
    client: &reqwest::Client,
    repo: &str,
    token: &str,
) -> LauncherResult<HfListing> {
    if !valid_repo_id(repo) {
        return Err(LauncherError::InvalidRequest(format!(
            "invalid repository '{repo}' (expected owner/name)"
        )));
    }
    let url = format!("https://huggingface.co/api/models/{repo}/tree/main");
    let mut req = client
        .get(&url)
        .header("User-Agent", "infernix-launcher/0.1");
    if !token.trim().is_empty() {
        req = req.bearer_auth(token.trim());
    }
    let resp = req.send().await?;
    if !resp.status().is_success() {
        return Err(LauncherError::BadGateway(format!(
            "Hugging Face Hub returned HTTP {} for {repo}",
            resp.status()
        )));
    }
    let items: serde_json::Value = resp.json().await?;
    let mut files = Vec::new();
    if let Some(arr) = items.as_array() {
        for item in arr {
            if item.get("type").and_then(|v| v.as_str()) != Some("file") {
                continue;
            }
            let Some(path) = item.get("path").and_then(|v| v.as_str()) else {
                continue;
            };
            let size = item.get("size").and_then(|v| v.as_u64()).unwrap_or(0);
            let sha256 = item
                .get("lfs")
                .and_then(|l| l.get("oid"))
                .and_then(|v| v.as_str())
                .map(str::to_owned);
            files.push(HfFile {
                path: path.to_owned(),
                size,
                sha256,
            });
        }
    }
    Ok(HfListing {
        repo: repo.to_owned(),
        revision: "main".into(),
        files,
    })
}
