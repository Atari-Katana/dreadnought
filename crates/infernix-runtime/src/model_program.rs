//! Unified loaded-model wrapper (`Qwen3_5`, `Qwen4`, `Inkling2`), optional neural drafter
//! execution/sync, GPU KV+GDN+drafter snapshot capture/restore, and causal NLL scoring.

use std::path::Path;

use infernix_artifact::reader::ArtifactReader;
use infernix_core::cuda::{CudaContext, CudaStream};
use infernix_core::kv_format::KvCacheStorage;
use infernix_models::drafter_block::{capture_kv_layers, ingest_tap_prefix, restore_kv_layers};
use infernix_models::drafter_config::{DrafterKind, DrafterTargetMeta};
use infernix_models::drafter_forward::DraftOutput;
use infernix_models::drafter_taps::{
    TargetTapOutput, inkling2_forward_with_taps, qwen3_5_forward_with_taps, qwen4_forward_with_taps,
};
use infernix_models::drafter_weights::{DrafterModel, DrafterState};
use infernix_models::inkling2_forward::{Inkling2Model, Inkling2State};
use infernix_models::load_options::LoadOptions;
use infernix_models::qwen3_5_forward::{Qwen3_5Model, Qwen3_5State};
use infernix_models::qwen4_forward::{Qwen4Model, Qwen4State};
use infernix_models::registry::Architecture;
use infernix_models::weights_loader::{ArtifactWeightStore, DeviceWeight};

use crate::error::{RuntimeError, RuntimeResult};
pub use crate::model_snapshot::{HostStateSnapshot, inspect_artifact_metadata};
use crate::model_snapshot::{capture_gdn, restore_gdn};
use crate::sampling::log_softmax_row;
use crate::types::{ModelMetadata, ScoreResult};

pub enum TargetState {
    Qwen3_5(Box<Qwen3_5State>),
    Qwen4(Qwen4State),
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
            TargetState::Qwen3_5(s) => s.past_len = new_len,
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

pub enum TargetModel {
    Qwen3_5(Qwen3_5Model),
    Qwen4(Box<Qwen4Model>),
    Inkling2(Inkling2Model),
}

pub struct LoadedModel {
    pub target: TargetModel,
    pub drafter: Option<DrafterModel>,
    pub kv_format: KvCacheStorage,
}

impl LoadedModel {
    pub fn load(
        ctx: &CudaContext,
        path: &Path,
        opts: &LoadOptions,
    ) -> RuntimeResult<(Self, ModelMetadata)> {
        Self::load_with_kv(ctx, path, opts, opts.reference_kv)
    }

    pub fn load_with_kv(
        ctx: &CudaContext,
        path: &Path,
        opts: &LoadOptions,
        kv_format: KvCacheStorage,
    ) -> RuntimeResult<(Self, ModelMetadata)> {
        let meta = inspect_artifact_metadata(path)?;
        let target = match meta.arch {
            Architecture::Qwen3_5 | Architecture::Qwen3_5Moe => {
                TargetModel::Qwen3_5(Qwen3_5Model::load(ctx, path, opts)?)
            }
            Architecture::Qwen4 => TargetModel::Qwen4(Box::new(Qwen4Model::load(ctx, path, opts)?)),
            Architecture::Inkling2Loop => {
                TargetModel::Inkling2(Inkling2Model::load(ctx, path, opts)?)
            }
        };
        let reader = ArtifactReader::open(path)?;
        if let Some(hd) = reader
            .directory()
            .components
            .get("text")
            .and_then(|c| c.config.get("head_dim"))
            .and_then(|v| v.as_i64())
            .and_then(|h| i32::try_from(h).ok())
            .filter(|&h| h > 0)
        {
            infernix_core::kv_format::paged_kv_storage_layout(kv_format, hd)?;
        }
        let st = CudaStream::new(ctx)?;
        let (store, head, _) = target.weights_ref();
        let dm = target.drafter_meta();
        let drafter = DrafterModel::load(ctx, &st, reader.directory(), store, head, dm, opts)?;
        Ok((
            Self {
                target,
                drafter,
                kv_format,
            },
            meta,
        ))
    }

    pub fn new_state(&self, ctx: &CudaContext, max_seq_len: usize) -> RuntimeResult<LaneState> {
        self.new_state_with_kv(ctx, max_seq_len, self.kv_format)
    }

    pub fn new_state_with_kv(
        &self,
        ctx: &CudaContext,
        max_seq_len: usize,
        storage: KvCacheStorage,
    ) -> RuntimeResult<LaneState> {
        let target = match &self.target {
            TargetModel::Qwen3_5(m) => {
                TargetState::Qwen3_5(Box::new(m.new_state_with_kv(ctx, max_seq_len, storage)?))
            }
            TargetModel::Qwen4(m) => {
                TargetState::Qwen4(m.new_state_with_kv(ctx, max_seq_len, storage)?)
            }
            TargetModel::Inkling2(m) => {
                TargetState::Inkling2(m.new_state_with_kv(ctx, max_seq_len, storage)?)
            }
        };
        let drafter = self
            .drafter
            .as_ref()
            .map(|d| DrafterState::alloc(ctx, d, max_seq_len))
            .transpose()?;
        Ok(LaneState { target, drafter })
    }

    pub fn vocab_size(&self) -> usize {
        match &self.target {
            TargetModel::Qwen3_5(m) => m.config.text.vocab_size as usize,
            TargetModel::Qwen4(m) => m.config.vocab_size as usize,
            TargetModel::Inkling2(m) => m.config.text.vocab_size as usize,
        }
    }

    pub fn has_gdn_state(&self) -> bool {
        match &self.target {
            TargetModel::Qwen3_5(m) => {
                !m.weights.layers.is_empty() && m.config.text.linear_attention_layers > 0
            }
            TargetModel::Qwen4(m) => m.config.gdn_layers > 0,
            TargetModel::Inkling2(_) => false,
        }
    }

    pub fn drafter_default_steps(&self) -> usize {
        self.drafter
            .as_ref()
            .map_or(0, DrafterModel::default_draft_steps)
    }

    pub fn forward(
        &self,
        ctx: &CudaContext,
        st: &CudaStream,
        lane: &mut LaneState,
        toks: &[i32],
        ablate: bool,
    ) -> RuntimeResult<Vec<f32>> {
        Ok(match (&self.target, &mut lane.target) {
            (TargetModel::Qwen3_5(m), TargetState::Qwen3_5(s)) => {
                m.forward(ctx, st, s, toks, None, ablate)?
            }
            (TargetModel::Qwen4(m), TargetState::Qwen4(s)) => m.forward(ctx, st, s, toks)?,
            (TargetModel::Inkling2(m), TargetState::Inkling2(s)) => m.forward(ctx, st, s, toks)?,
            _ => unreachable!("mismatched model and state variant"),
        })
    }

    pub fn forward_tapped(
        &self,
        ctx: &CudaContext,
        st: &CudaStream,
        lane: &mut LaneState,
        toks: &[i32],
        ablate: bool,
    ) -> RuntimeResult<TargetTapOutput> {
        let taps = self
            .drafter
            .as_ref()
            .map_or(&[][..], DrafterModel::target_layer_ids);
        Ok(match (&self.target, &mut lane.target) {
            (TargetModel::Qwen3_5(m), TargetState::Qwen3_5(s)) => {
                qwen3_5_forward_with_taps(m, ctx, st, s, toks, taps, ablate)?
            }
            (TargetModel::Qwen4(m), TargetState::Qwen4(s)) => {
                qwen4_forward_with_taps(m, ctx, st, s, toks, taps)?
            }
            (TargetModel::Inkling2(m), TargetState::Inkling2(s)) => {
                inkling2_forward_with_taps(m, ctx, st, s, toks, taps)?
            }
            _ => unreachable!("mismatched model and state variant"),
        })
    }

    pub fn forward_prefill(
        &self,
        ctx: &CudaContext,
        st: &CudaStream,
        lane: &mut LaneState,
        toks: &[i32],
        ablate: bool,
    ) -> RuntimeResult<Vec<f32>> {
        if self.drafter.is_none()
            && let (TargetModel::Qwen3_5(m), TargetState::Qwen3_5(s)) =
                (&self.target, &mut lane.target)
        {
            return Ok(m.forward_last(ctx, st, s, toks, None, ablate)?);
        }
        self.forward_and_ingest(ctx, st, lane, toks, ablate)
    }

    pub fn forward_and_ingest(
        &self,
        ctx: &CudaContext,
        st: &CudaStream,
        lane: &mut LaneState,
        toks: &[i32],
        ablate: bool,
    ) -> RuntimeResult<Vec<f32>> {
        if self.drafter.is_none() {
            return self.forward(ctx, st, lane, toks, ablate);
        }
        let tap = self.forward_tapped(ctx, st, lane, toks, ablate)?;
        self.ingest_drafter_prefix(ctx, st, lane, toks, &tap, toks.len())?;
        Ok(tap.logits)
    }

    pub fn ingest_drafter_prefix(
        &self,
        ctx: &CudaContext,
        st: &CudaStream,
        lane: &mut LaneState,
        toks: &[i32],
        tap: &TargetTapOutput,
        commit: usize,
    ) -> RuntimeResult<()> {
        let (Some(dm), Some(ds)) = (&self.drafter, &mut lane.drafter) else {
            return Ok(());
        };
        let (tp, lh, emb) = (
            tap.tapped.as_ref(),
            &tap.last_hidden,
            self.target.weights_ref().2,
        );
        Ok(ingest_tap_prefix(
            dm, ctx, st, ds, toks, tp, lh, commit, emb,
        )?)
    }

    pub fn propose_neural_draft(
        &self,
        ctx: &CudaContext,
        st: &CudaStream,
        lane: &mut LaneState,
        anchor: i32,
        steps: usize,
    ) -> RuntimeResult<Option<DraftOutput>> {
        let (Some(dm), Some(ds)) = (&self.drafter, &mut lane.drafter) else {
            return Ok(None);
        };
        if dm.kind == DrafterKind::Mtp && ds.last_target_hidden.is_none() {
            return Ok(None);
        }
        let (_, head, emb) = self.target.weights_ref();
        Ok(Some(
            dm.propose(ctx, st, ds, anchor, steps, emb, head, false)?,
        ))
    }

    pub fn causal_score(
        &self,
        ctx: &CudaContext,
        st: &CudaStream,
        toks: &[i32],
        first_target: usize,
        ablate: bool,
        max_ctx: usize,
    ) -> RuntimeResult<ScoreResult> {
        if toks.len() < 2 || first_target >= toks.len() {
            return Err(RuntimeError::InvalidOptions(
                "causal scoring requires >= 2 tokens and first_target < tokens.len()".into(),
            ));
        }
        let mut lane = self.new_state(ctx, max_ctx.max(toks.len()))?;
        let (vocab, start) = (self.vocab_size(), first_target.max(1));
        let logits = self.forward(ctx, st, &mut lane, &toks[..toks.len() - 1], ablate)?;
        let (mut token_logprobs, mut nll_sum) = (Vec::with_capacity(toks.len() - start), 0.0f64);
        for (target_pos, &tid) in toks.iter().enumerate().skip(start) {
            let row = &logits[(target_pos - 1) * vocab..target_pos * vocab];
            if tid < 0 || (tid as usize) >= vocab {
                return Err(RuntimeError::InvalidOptions(format!(
                    "target token {tid} out of vocab range [0, {vocab})"
                )));
            }
            let lp = log_softmax_row(row)[tid as usize];
            token_logprobs.push(lp);
            nll_sum -= lp;
        }
        let scored = token_logprobs.len();
        let mean_nll = nll_sum / (scored as f64);
        Ok(ScoreResult {
            token_logprobs,
            mean_nll,
            perplexity: mean_nll.exp(),
            scored_tokens: scored,
        })
    }

    pub fn last_token_logits(
        &self,
        ctx: &CudaContext,
        st: &CudaStream,
        toks: &[i32],
        ablate: bool,
        max_ctx: usize,
    ) -> RuntimeResult<Vec<f32>> {
        if toks.is_empty() {
            return Err(RuntimeError::InvalidOptions(
                "next_token_logits requires >= 1 token".into(),
            ));
        }
        let mut lane = self.new_state(ctx, max_ctx.max(toks.len()))?;
        if let (TargetModel::Qwen3_5(m), TargetState::Qwen3_5(s)) = (&self.target, &mut lane.target)
        {
            return Ok(m.forward_last(ctx, st, s, toks, None, ablate)?);
        }
        let vocab = self.vocab_size();
        let all = self.forward(ctx, st, &mut lane, toks, ablate)?;
        Ok(all[all.len() - vocab..].to_vec())
    }
}

impl TargetModel {
    fn weights_ref(&self) -> (&ArtifactWeightStore, &DeviceWeight, &DeviceWeight) {
        match self {
            Self::Qwen3_5(m) => (&m.store, &m.weights.output_head, &m.weights.token_embedding),
            Self::Qwen4(m) => (&m.store, &m.weights.output_head, &m.weights.token_embedding),
            Self::Inkling2(m) => (&m.store, &m.weights.output_head, &m.weights.token_embedding),
        }
    }

    fn drafter_meta(&self) -> DrafterTargetMeta {
        match self {
            Self::Qwen3_5(m) => DrafterTargetMeta::from_qwen3_5(&m.config),
            Self::Qwen4(m) => DrafterTargetMeta::from_qwen4(&m.config),
            Self::Inkling2(m) => DrafterTargetMeta::from_inkling2(&m.config),
        }
    }
}
