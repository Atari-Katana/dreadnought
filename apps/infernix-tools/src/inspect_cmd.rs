//! `inspect` and `validate` commands for `.infernix` v3 containers.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use infernix_artifact::reader::ArtifactReader;
use infernix_artifact::schema::{ArtifactObject, ObjectHandle};
use infernix_product::logging::format_pretty_bytes;
use serde_json::{Value, json};

pub fn cmd_inspect(artifact: &Path, json_out: bool) -> Result<(), String> {
    let reader = ArtifactReader::open(artifact)
        .map_err(|e| format!("failed to open '{}': {e}", artifact.display()))?;
    let dir = reader.directory();

    let mut format_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut format_bytes: BTreeMap<String, u64> = BTreeMap::new();
    let mut resources = Vec::new();
    for obj in &dir.objects {
        match obj {
            ArtifactObject::Tensor(t) => {
                *format_counts.entry(t.format.clone()).or_default() += 1;
                *format_bytes.entry(t.format.clone()).or_default() += t.bytes;
            }
            ArtifactObject::Resource(r) => {
                resources.push(json!({ "id": r.id, "encoding": r.encoding, "bytes": r.bytes }));
            }
        }
    }

    let components: BTreeMap<String, Value> = dir
        .components
        .iter()
        .map(|(k, c)| {
            (
                k.clone(),
                json!({
                    "architectures": c.config.get("architectures"),
                    "model_type": c.config.get("model_type"),
                    "vocab_size": c.config.get("vocab_size"),
                    "num_hidden_layers": c.config.get("num_hidden_layers"),
                    "max_position_embeddings": c.config.get("max_position_embeddings"),
                }),
            )
        })
        .collect();

    if json_out {
        let out = json!({
            "path": artifact.to_string_lossy(),
            "format_version": 3,
            "files": dir.files.len(),
            "payload_bytes": dir.payload_bytes,
            "objects": dir.objects.len(),
            "bindings": dir.bindings.len(),
            "uses": dir.uses.len(),
            "components": components,
            "tensor_formats": format_counts,
            "tensor_bytes_by_format": format_bytes,
            "resources": resources,
        });
        println!(
            "{}",
            serde_json::to_string_pretty(&out).map_err(|e| e.to_string())?
        );
        return Ok(());
    }

    println!("artifact: {}", artifact.display());
    println!(
        "v3 shards={} payload={} ({}) objects={} bindings={}",
        dir.files.len(),
        dir.payload_bytes,
        format_pretty_bytes(dir.payload_bytes),
        dir.objects.len(),
        dir.bindings.len()
    );
    for (name, c) in &components {
        println!("component[{name}]: {c}");
    }
    for (fmt, cnt) in &format_counts {
        let b = format_bytes.get(fmt).copied().unwrap_or(0);
        println!("  format {fmt}: {cnt} tensors ({})", format_pretty_bytes(b));
    }
    for r in &resources {
        println!("  resource: {r}");
    }
    Ok(())
}

pub fn cmd_validate(artifact: &Path) -> Result<(), String> {
    let reader =
        ArtifactReader::open(artifact).map_err(|e| format!("artifact open failed: {e}"))?;
    let dir = reader.directory();
    let parent = artifact.parent().unwrap_or_else(|| Path::new("."));

    for (idx, f) in dir.files.iter().enumerate() {
        let p = match &f.path {
            None => artifact.to_path_buf(),
            Some(rel) => parent.join(rel),
        };
        let meta =
            fs::metadata(&p).map_err(|e| format!("shard {idx} '{}' missing: {e}", p.display()))?;
        if meta.len() < f.payload_bytes {
            return Err(format!(
                "shard {idx} '{}' truncated ({} < {} payload bytes)",
                p.display(),
                meta.len(),
                f.payload_bytes
            ));
        }
    }

    let mut verified_bytes = 0u64;
    for (idx, obj) in dir.objects.iter().enumerate() {
        let data = reader
            .read_object(ObjectHandle(idx))
            .map_err(|e| format!("object[{idx}] '{}' read failed: {e}", obj.id()))?;
        if data.len() as u64 != obj.bytes() {
            return Err(format!(
                "object '{}' length mismatch ({} != {})",
                obj.id(),
                data.len(),
                obj.bytes()
            ));
        }
        verified_bytes += data.len() as u64;
    }

    println!(
        "validated {}: {} shards, {} objects ({} verified bytes)",
        artifact.display(),
        dir.files.len(),
        dir.objects.len(),
        format_pretty_bytes(verified_bytes)
    );
    Ok(())
}
