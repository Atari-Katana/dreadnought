//! Unified loaded-model wrapper (`Qwen3_5`, `Qwen4`, `Inkling2`), real GPU KV+GDN host snapshot
//! capture/restore for prefix cache reuse and speculative rollback, and causal NLL scoring.

use std::path::Path;

use infernix_artifact::reader::ArtifactReader;
use infernix_core::cuda::{CudaContext, CudaStream};
use infernix_core::kv_format::PAGED_KV_PAGE_SIZE;
use infernix_models::gdn_layer::GdnLayerState;
use infernix_models::inkling2_forward::{Inkling2Model, Inkling2State};
use infernix_models::kv_state::PagedKvLayer;
use infernix_models::load_options::LoadOptions;
use infernix_models::qwen3_5_forward::{Qwen3_5Model, Qwen3_5State};
use infernix_models::qwen4_forward::{Qwen4Model, Qwen4State};
use infernix_models::registry::{Architecture, resolve_architecture};

use crate::error::{RuntimeError, RuntimeResult};
use crate::sampling::log_softmax_row;
use crate::types::{ModelMetadata, ScoreResult};

/// Full host-resident GPU KV & GDN snapshot at exact sequence frontier `past_len`.
#[derive(Debug, Clone)]
pub struct HostStateSnapshot {
    pub past_len: usize,
    pub kv_layers: Vec<(Vec<u8>, Vec<u8>)>,
    pub gdn_layers: Vec<(Vec<u8>, Vec<u8>)>,
    pub token_history: Vec<i32>,
}

/// Active GPU state for one request lane across all model families.
pub enum LaneState {
    Qwen3_5(Qwen3_5State),
    Qwen4(Qwen4State),
    Inkling2(Inkling2State),
}

impl LaneState {
    pub fn past_len(&self) -> usize {
        match self {
            Self::Qwen3_5(s) => s.past_len,
            Self::Qwen4(s) => s.past_len,
            Self::Inkling2(s) => s.past_len,
        }
    }

    /// Truncates sequence position and Qwen4 history (safe for pure-KV rollback or full snapshot restore).
    pub fn truncate_len(&mut self, new_len: usize) {
        match self {
            Self::Qwen3_5(s) => s.past_len = new_len,
            Self::Qwen4(s) => {
                s.past_len = new_len;
                s.token_history.truncate(new_len);
            }
            Self::Inkling2(s) => s.past_len = new_len,
        }
    }

    pub fn reset(&mut self) -> RuntimeResult<()> {
        match self {
            Self::Qwen3_5(s) => s.reset()?,
            Self::Qwen4(s) => s.reset()?,
            Self::Inkling2(s) => s.reset()?,
        }
        Ok(())
    }

    /// Copies the active GPU KV prefix (`past_len`) and full GDN recurrent buffers to host memory.
    pub fn capture_snapshot(&self, stream: &CudaStream) -> RuntimeResult<HostStateSnapshot> {
        stream.synchronize()?;
        let (kvs, gdns, hist, past_len) = match self {
            Self::Qwen3_5(s) => (&s.kv_layers[..], &s.gdn_layers[..], Vec::new(), s.past_len),
            Self::Qwen4(s) => (
                &s.kv_layers[..],
                &s.gdn_layers[..],
                s.token_history.clone(),
                s.past_len,
            ),
            Self::Inkling2(s) => (&s.kv_layers[..], &[][..], Vec::new(), s.past_len),
        };
        let kv_layers = capture_kv_layers(kvs, past_len)?;
        let gdn_layers = capture_gdn_layers(gdns)?;
        Ok(HostStateSnapshot {
            past_len,
            kv_layers,
            gdn_layers,
            token_history: hist,
        })
    }

    /// Restores GPU KV prefix pages and GDN recurrent state from a host snapshot.
    pub fn restore_snapshot(
        &mut self,
        stream: &CudaStream,
        snap: &HostStateSnapshot,
    ) -> RuntimeResult<()> {
        stream.synchronize()?;
        match self {
            Self::Qwen3_5(s) => {
                restore_kv_layers(&mut s.kv_layers, &snap.kv_layers)?;
                restore_gdn_layers(&mut s.gdn_layers, &snap.gdn_layers)?;
                s.past_len = snap.past_len;
            }
            Self::Qwen4(s) => {
                restore_kv_layers(&mut s.kv_layers, &snap.kv_layers)?;
                restore_gdn_layers(&mut s.gdn_layers, &snap.gdn_layers)?;
                s.past_len = snap.past_len;
                s.token_history = snap.token_history.clone();
            }
            Self::Inkling2(s) => {
                restore_kv_layers(&mut s.kv_layers, &snap.kv_layers)?;
                s.past_len = snap.past_len;
            }
        }
        Ok(())
    }
}

fn kv_prefix_byte_len(layer: &PagedKvLayer, past_len: usize) -> usize {
    if past_len == 0 {
        return 0;
    }
    let pages = past_len
        .div_ceil(PAGED_KV_PAGE_SIZE as usize)
        .min(layer.max_pages);
    pages * layer.n_kv_heads * (PAGED_KV_PAGE_SIZE as usize) * layer.head_dim * 2
}

fn capture_kv_layers(
    kvs: &[PagedKvLayer],
    past_len: usize,
) -> RuntimeResult<Vec<(Vec<u8>, Vec<u8>)>> {
    let mut out = Vec::with_capacity(kvs.len());
    for l in kvs {
        let n = kv_prefix_byte_len(l, past_len);
        let mut kb = vec![0u8; n];
        let mut vb = vec![0u8; n];
        if n > 0 {
            l.k_cache.copy_to_host(&mut kb)?;
            l.v_cache.copy_to_host(&mut vb)?;
        }
        out.push((kb, vb));
    }
    Ok(out)
}

fn restore_kv_layers(kvs: &mut [PagedKvLayer], src: &[(Vec<u8>, Vec<u8>)]) -> RuntimeResult<()> {
    if kvs.len() != src.len() {
        return Err(RuntimeError::PersistCorrupt(
            "snapshot KV layer count mismatch".into(),
        ));
    }
    for (dst, (kb, vb)) in kvs.iter_mut().zip(src.iter()) {
        if !kb.is_empty() {
            dst.k_cache.copy_from_host(kb)?;
            dst.v_cache.copy_from_host(vb)?;
        }
    }
    Ok(())
}

fn capture_gdn_layers(gdns: &[GdnLayerState]) -> RuntimeResult<Vec<(Vec<u8>, Vec<u8>)>> {
    let mut out = Vec::with_capacity(gdns.len());
    for g in gdns {
        let mut conv = vec![0u8; g.conv_bf16.bytes()];
        let mut rec = vec![0u8; g.recurrent_f32.bytes()];
        g.conv_bf16.copy_to_host(&mut conv)?;
        g.recurrent_f32.copy_to_host(&mut rec)?;
        out.push((conv, rec));
    }
    Ok(out)
}

fn restore_gdn_layers(gdns: &mut [GdnLayerState], src: &[(Vec<u8>, Vec<u8>)]) -> RuntimeResult<()> {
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

/// Loaded native model across all supported architectures.
pub enum LoadedModel {
    Qwen3_5(Qwen3_5Model),
    Qwen4(Box<Qwen4Model>),
    Inkling2(Inkling2Model),
}

pub fn inspect_artifact_metadata(path: &Path) -> RuntimeResult<ModelMetadata> {
    let reader = ArtifactReader::open(path)?;
    let dir = reader.directory();
    let weights_bytes: u64 = dir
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
        .and_then(|v| v.as_array())
        .and_then(|a| a.first())
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let model_type = cfg.get("model_type").and_then(|v| v.as_str()).unwrap_or("");
    let arch = resolve_architecture(arch_name, model_type)?;
    let vocab_size = cfg.get("vocab_size").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    let max_position_embeddings = cfg
        .get("max_position_embeddings")
        .and_then(|v| v.as_u64())
        .unwrap_or(2048) as u32;
    let eos_token_id = cfg
        .get("eos_token_id")
        .and_then(|v| v.as_i64())
        .map(|v| v as i32);
    Ok(ModelMetadata {
        arch,
        vocab_size,
        max_position_embeddings,
        eos_token_id,
        weights_bytes,
    })
}

impl LoadedModel {
    pub fn load(
        ctx: &CudaContext,
        path: &Path,
        opts: &LoadOptions,
    ) -> RuntimeResult<(Self, ModelMetadata)> {
        let meta = inspect_artifact_metadata(path)?;
        let model = match meta.arch {
            Architecture::Qwen3_5 | Architecture::Qwen3_5Moe => {
                Self::Qwen3_5(Qwen3_5Model::load(ctx, path, opts)?)
            }
            Architecture::Qwen4 => Self::Qwen4(Box::new(Qwen4Model::load(ctx, path, opts)?)),
            Architecture::Inkling2Loop => Self::Inkling2(Inkling2Model::load(ctx, path, opts)?),
        };
        Ok((model, meta))
    }

    pub fn new_state(&self, ctx: &CudaContext, max_seq_len: usize) -> RuntimeResult<LaneState> {
        Ok(match self {
            Self::Qwen3_5(m) => LaneState::Qwen3_5(m.new_state(ctx, max_seq_len)?),
            Self::Qwen4(m) => LaneState::Qwen4(m.new_state(ctx, max_seq_len)?),
            Self::Inkling2(m) => LaneState::Inkling2(m.new_state(ctx, max_seq_len)?),
        })
    }

    pub fn vocab_size(&self) -> usize {
        match self {
            Self::Qwen3_5(m) => m.config.text.vocab_size as usize,
            Self::Qwen4(m) => m.config.vocab_size as usize,
            Self::Inkling2(m) => m.config.text.vocab_size as usize,
        }
    }

    pub fn has_gdn_state(&self) -> bool {
        match self {
            Self::Qwen3_5(m) => {
                !m.weights.layers.is_empty() && m.config.text.linear_attention_layers > 0
            }
            Self::Qwen4(m) => m.config.gdn_layers > 0,
            Self::Inkling2(_) => false,
        }
    }

    /// Runs GPU forward pass for `tokens` on `state`, returning `[tokens.len() * vocab_size]` FP32 logits.
    pub fn forward(
        &self,
        ctx: &CudaContext,
        stream: &CudaStream,
        state: &mut LaneState,
        tokens: &[i32],
        apply_ablate: bool,
    ) -> RuntimeResult<Vec<f32>> {
        let logits = match (self, state) {
            (Self::Qwen3_5(m), LaneState::Qwen3_5(s)) => {
                m.forward(ctx, stream, s, tokens, None, apply_ablate)?
            }
            (Self::Qwen4(m), LaneState::Qwen4(s)) => m.forward(ctx, stream, s, tokens)?,
            (Self::Inkling2(m), LaneState::Inkling2(s)) => m.forward(ctx, stream, s, tokens)?,
            _ => unreachable!("mismatched model and state variant"),
        };
        Ok(logits)
    }

    /// Evaluates causal negative log-likelihood & perplexity over `tokens[first_target..]` on GPU.
    pub fn causal_score(
        &self,
        ctx: &CudaContext,
        stream: &CudaStream,
        tokens: &[i32],
        first_target: usize,
        apply_ablate: bool,
        max_ctx: usize,
    ) -> RuntimeResult<ScoreResult> {
        if tokens.len() < 2 || first_target >= tokens.len() {
            return Err(RuntimeError::InvalidOptions(
                "causal scoring requires >= 2 tokens and first_target < tokens.len()".into(),
            ));
        }
        let mut st = self.new_state(ctx, max_ctx.max(tokens.len()))?;
        let vocab = self.vocab_size();
        let start = first_target.max(1);
        let logits = self.forward(
            ctx,
            stream,
            &mut st,
            &tokens[..tokens.len() - 1],
            apply_ablate,
        )?;
        let mut token_logprobs = Vec::with_capacity(tokens.len() - start);
        let mut nll_sum = 0.0f64;
        for (target_pos, &tid) in tokens.iter().enumerate().skip(start) {
            let row_idx = target_pos - 1;
            let row = &logits[row_idx * vocab..(row_idx + 1) * vocab];
            let lsm = log_softmax_row(row);
            if tid < 0 || (tid as usize) >= vocab {
                return Err(RuntimeError::InvalidOptions(format!(
                    "target token {tid} out of vocab range [0, {vocab})"
                )));
            }
            let lp = lsm[tid as usize];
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

    /// Evaluates one prefill pass on `tokens` and returns only the final `[vocab_size]` FP32 logits.
    pub fn last_token_logits(
        &self,
        ctx: &CudaContext,
        stream: &CudaStream,
        tokens: &[i32],
        apply_ablate: bool,
        max_ctx: usize,
    ) -> RuntimeResult<Vec<f32>> {
        if tokens.is_empty() {
            return Err(RuntimeError::InvalidOptions(
                "next_token_logits requires >= 1 token".into(),
            ));
        }
        let mut st = self.new_state(ctx, max_ctx.max(tokens.len()))?;
        let vocab = self.vocab_size();
        let all = self.forward(ctx, stream, &mut st, tokens, apply_ablate)?;
        Ok(all[all.len() - vocab..].to_vec())
    }
}
