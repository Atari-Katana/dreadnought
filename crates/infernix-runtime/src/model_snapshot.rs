//! Artifact metadata inspection and host-side KV/GDN state snapshot capture/restore.

use std::path::Path;

use infernix_artifact::reader::ArtifactReader;
use infernix_core::cuda::{CudaContext, CudaStream};
use infernix_models::drafter_block::{
    DrafterHostSnapshot, KvLayerSnapshot, capture_kv_layers, copy_buf_host, restore_kv_layers,
};
use infernix_models::drafter_weights::DrafterState;
use infernix_models::gdn_layer::{
    GdnDeviceBackup, GdnLayerState, capture_gdn_device_backup, restore_gdn_device_backup,
};
use infernix_models::inkling2_forward::Inkling2State;
use infernix_models::qwen3_5_forward::Qwen3_5State;
use infernix_models::qwen4_forward::Qwen4State;
use infernix_models::registry::resolve_architecture;

use crate::error::{RuntimeError, RuntimeResult};
use crate::types::ModelMetadata;

pub enum TargetState {
    Qwen3_5(Box<Qwen3_5State>),
    Qwen4(Box<Qwen4State>),
    Inkling2(Inkling2State),
}

pub struct LaneState {
    pub target: TargetState,
    pub drafter: Option<DrafterState>,
}

impl LaneState {
    pub fn past_len(&self) -> usize {
        match &self.target {
            TargetState::Qwen3_5(s) => s.past_len,
            TargetState::Qwen4(s) => s.past_len,
            TargetState::Inkling2(s) => s.past_len,
        }
    }

    pub fn truncate_len(&mut self, new_len: usize) {
        match &mut self.target {
            TargetState::Qwen3_5(s) => {
                s.past_len = new_len;
            }
            TargetState::Qwen4(s) => {
                s.past_len = new_len;
                s.token_history.truncate(new_len);
            }
            TargetState::Inkling2(s) => s.past_len = new_len,
        }
    }

    pub fn reset(&mut self) -> RuntimeResult<()> {
        match &mut self.target {
            TargetState::Qwen3_5(s) => s.reset()?,
            TargetState::Qwen4(s) => s.reset()?,
            TargetState::Inkling2(s) => s.reset()?,
        }
        if let Some(d) = &mut self.drafter {
            d.reset()?;
        }
        Ok(())
    }

    /// Resets sequence cursor and zeroes recurrent GDN/drafter states asynchronously on `stream`
    /// without clearing unreferenced paged KV slots, preparing this `LaneState` for pool reuse.
    pub fn reset_for_reuse(&mut self, stream: &CudaStream) -> RuntimeResult<()> {
        match &mut self.target {
            TargetState::Qwen3_5(s) => {
                s.past_len = 0;
                s.rope_pos_offset = 0;
                s.beacon_kv_len = 0;
                s.decode_graph.disabled = false;
                for g in &mut s.gdn_layers {
                    g.reset_async(stream)?;
                }
            }
            TargetState::Qwen4(s) => {
                s.past_len = 0;
                s.token_history.clear();
                for g in &mut s.gdn_layers {
                    g.reset_async(stream)?;
                }
            }
            TargetState::Inkling2(s) => {
                s.past_len = 0;
            }
        }
        if let Some(d) = &mut self.drafter {
            d.reset()?;
        }
        Ok(())
    }

    /// Captures only GDN recurrent buffers into device memory on `stream` (no PCIe D2H copy).
    pub fn capture_gdn_backup(
        &self,
        ctx: &CudaContext,
        stream: &CudaStream,
        backup: &mut Option<GdnDeviceBackup>,
    ) -> RuntimeResult<()> {
        let gdns = match &self.target {
            TargetState::Qwen3_5(s) => &s.gdn_layers[..],
            TargetState::Qwen4(s) => &s.gdn_layers[..],
            TargetState::Inkling2(_) => &[][..],
        };
        if !gdns.is_empty() {
            capture_gdn_device_backup(ctx, stream, gdns, backup)?;
        }
        Ok(())
    }

    /// Restores GDN recurrent buffers asynchronously from `backup` on GPU.
    pub fn restore_gdn_backup(
        &mut self,
        stream: &CudaStream,
        backup: &GdnDeviceBackup,
    ) -> RuntimeResult<()> {
        let gdns = match &mut self.target {
            TargetState::Qwen3_5(s) => &mut s.gdn_layers[..],
            TargetState::Qwen4(s) => &mut s.gdn_layers[..],
            TargetState::Inkling2(_) => &mut [][..],
        };
        if !gdns.is_empty() {
            restore_gdn_device_backup(stream, gdns, backup)?;
        }
        Ok(())
    }

    pub fn capture_snapshot(&self, stream: &CudaStream) -> RuntimeResult<HostStateSnapshot> {
        stream.synchronize()?;
        let past_len = self.past_len();
        let (kvs, gdns, token_history) = match &self.target {
            TargetState::Qwen3_5(s) => (&s.kv_layers[..], &s.gdn_layers[..], Vec::new()),
            TargetState::Qwen4(s) => (&s.kv_layers[..], &s.gdn_layers[..], s.token_history.clone()),
            TargetState::Inkling2(s) => (&s.kv_layers[..], &[][..], Vec::new()),
        };
        let drafter = self
            .drafter
            .as_ref()
            .map(DrafterState::capture_host)
            .transpose()?;
        Ok(HostStateSnapshot {
            past_len,
            kv_layers: capture_kv_layers(kvs, past_len)?,
            gdn_layers: capture_gdn(gdns)?,
            token_history,
            drafter,
        })
    }

    pub fn restore_snapshot(
        &mut self,
        ctx: &CudaContext,
        stream: &CudaStream,
        snap: &HostStateSnapshot,
    ) -> RuntimeResult<()> {
        stream.synchronize()?;
        match &mut self.target {
            TargetState::Qwen3_5(s) => {
                restore_kv_layers(&mut s.kv_layers, &snap.kv_layers)?;
                restore_gdn(&mut s.gdn_layers, &snap.gdn_layers)?;
                s.past_len = snap.past_len;
            }
            TargetState::Qwen4(s) => {
                restore_kv_layers(&mut s.kv_layers, &snap.kv_layers)?;
                restore_gdn(&mut s.gdn_layers, &snap.gdn_layers)?;
                s.past_len = snap.past_len;
                s.token_history = snap.token_history.clone();
            }
            TargetState::Inkling2(s) => {
                restore_kv_layers(&mut s.kv_layers, &snap.kv_layers)?;
                s.past_len = snap.past_len;
            }
        }
        if let (Some(ds), Some(src)) = (&mut self.drafter, &snap.drafter) {
            ds.restore_host(ctx, src)?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct HostStateSnapshot {
    pub past_len: usize,
    pub kv_layers: Vec<KvLayerSnapshot>,
    pub gdn_layers: Vec<(Vec<u8>, Vec<u8>)>,
    pub token_history: Vec<i32>,
    pub drafter: Option<DrafterHostSnapshot>,
}

impl HostStateSnapshot {
    /// Returns total host-memory bytes retained by this KV/GDN/drafter snapshot.
    pub fn host_bytes(&self) -> u64 {
        let kv_bytes: u64 = self.kv_layers.iter().map(KvLayerSnapshot::host_bytes).sum();
        let gdn_bytes: u64 = self
            .gdn_layers
            .iter()
            .map(|(conv, rec)| conv.len() as u64 + rec.len() as u64)
            .sum();
        let hist_bytes = (self.token_history.len() * std::mem::size_of::<i32>()) as u64;
        let drafter_bytes = self
            .drafter
            .as_ref()
            .map_or(0, DrafterHostSnapshot::host_bytes);
        kv_bytes + gdn_bytes + hist_bytes + drafter_bytes
    }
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
    inspect_reader_metadata(&reader)
}

pub fn inspect_reader_metadata(reader: &ArtifactReader) -> RuntimeResult<ModelMetadata> {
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

pub(crate) fn stop_triggered(
    req: &crate::types::GenerationRequest,
    grammar: Option<&infernix_text::grammar::GrammarSession>,
    generated: &[i32],
    tok: i32,
) -> bool {
    let is_eos = !req.stop.ignore_eos && req.stop.eos_tokens.contains(&tok);
    let stopped_seq = req
        .stop
        .stop_sequences
        .iter()
        .any(|seq| !seq.is_empty() && generated.ends_with(seq));
    let reached_len = generated.len() >= req.max_tokens as usize;
    let grammar_done = grammar.is_some_and(|s| s.is_complete() && is_eos);
    is_eos || stopped_seq || reached_len || grammar_done
}

pub(crate) fn count_commit_until_stop(
    req: &crate::types::GenerationRequest,
    grammar: Option<&infernix_text::grammar::GrammarSession>,
    prev_generated: &[i32],
    accepted: &[(i32, f32)],
) -> usize {
    let mut sim = prev_generated.to_vec();
    for (idx, &(tok, _)) in accepted.iter().enumerate() {
        sim.push(tok);
        if stop_triggered(req, grammar, &sim, tok) {
            return idx + 1;
        }
    }
    accepted.len()
}

#[cfg(test)]
mod tests {
    use super::count_commit_until_stop;
    use crate::types::GenerationRequest;

    #[test]
    fn speculative_early_stop_truncates_commit_count() {
        let accepted = [(10, -0.1), (2, -0.2), (30, -0.3)];
        let mut req_eos = GenerationRequest::greedy(vec![1, 2, 3], 10);
        req_eos.stop.eos_tokens = vec![2];
        assert_eq!(count_commit_until_stop(&req_eos, None, &[7], &accepted), 2);

        let mut req_seq = GenerationRequest::greedy(vec![1, 2, 3], 10);
        req_seq.stop.stop_sequences = vec![vec![7, 10]];
        assert_eq!(count_commit_until_stop(&req_seq, None, &[7], &accepted), 1);

        let req_len = GenerationRequest::greedy(vec![1, 2, 3], 3);
        assert_eq!(
            count_commit_until_stop(&req_len, None, &[7, 8], &accepted),
            1
        );
    }
}
