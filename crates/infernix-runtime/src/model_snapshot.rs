//! Artifact metadata inspection and host-side KV/GDN state snapshot capture/restore.

use std::path::Path;

use infernix_artifact::reader::ArtifactReader;
use infernix_models::drafter_block::{DrafterHostSnapshot, KvLayerSnapshot, copy_buf_host};
use infernix_models::gdn_layer::GdnLayerState;
use infernix_models::registry::resolve_architecture;

use crate::error::{RuntimeError, RuntimeResult};
use crate::types::ModelMetadata;

#[derive(Debug, Clone)]
pub struct HostStateSnapshot {
    pub past_len: usize,
    pub kv_layers: Vec<KvLayerSnapshot>,
    pub gdn_layers: Vec<(Vec<u8>, Vec<u8>)>,
    pub token_history: Vec<i32>,
    pub drafter: Option<DrafterHostSnapshot>,
}

pub(crate) fn capture_gdn(gdns: &[GdnLayerState]) -> RuntimeResult<Vec<(Vec<u8>, Vec<u8>)>> {
    gdns.iter()
        .map(|g| {
            Ok((
                copy_buf_host(&g.conv_bf16)?,
                copy_buf_host(&g.recurrent_f32)?,
            ))
        })
        .collect()
}

pub(crate) fn restore_gdn(
    gdns: &mut [GdnLayerState],
    src: &[(Vec<u8>, Vec<u8>)],
) -> RuntimeResult<()> {
    if gdns.len() != src.len() {
        return Err(RuntimeError::PersistCorrupt(
            "snapshot GDN layer count mismatch".into(),
        ));
    }
    for (dst, (conv, rec)) in gdns.iter_mut().zip(src.iter()) {
        dst.conv_bf16.copy_from_host(conv)?;
        dst.recurrent_f32.copy_from_host(rec)?;
    }
    Ok(())
}

pub fn inspect_artifact_metadata(path: &Path) -> RuntimeResult<ModelMetadata> {
    let reader = ArtifactReader::open(path)?;
    let dir = reader.directory();
    let w_bytes: u64 = dir
        .objects
        .iter()
        .filter_map(|o| o.as_tensor())
        .map(|t| t.bytes)
        .sum();
    let cfg = &dir
        .components
        .get("text")
        .ok_or_else(|| RuntimeError::InvalidOptions("artifact missing 'text' component".into()))?
        .config;
    let arch_name = cfg
        .get("architectures")
        .and_then(|v| v.as_array()?.first()?.as_str())
        .unwrap_or("");
    let model_type = cfg.get("model_type").and_then(|v| v.as_str()).unwrap_or("");
    let arch = resolve_architecture(arch_name, model_type)?;
    let get_u64 = |k, def| cfg.get(k).and_then(|v| v.as_u64()).unwrap_or(def);
    let eos = cfg
        .get("eos_token_id")
        .and_then(|v| v.as_i64())
        .map(|v| v as i32);
    Ok(ModelMetadata {
        arch,
        vocab_size: get_u64("vocab_size", 0) as usize,
        max_position_embeddings: get_u64("max_position_embeddings", 2048) as u32,
        eos_token_id: eos,
        weights_bytes: w_bytes,
    })
}
