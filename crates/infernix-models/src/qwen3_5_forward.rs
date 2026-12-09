//! GPU forward executor for Qwen3.5 Dense & MoE models (`MOD-01`).

use std::path::Path;

use infernix_artifact::ablate_sidecar::AblateSidecar;
use infernix_artifact::peft_lora::PeftLoraAdapter;
use infernix_artifact::reader::ArtifactReader;
use infernix_core::cuda::{CudaContext, CudaStream, DeviceBuffer};
use infernix_ops::KernelCache;
use infernix_ops::adapters::direction_cut_bf16;
use infernix_ops::elementwise::embed_gather_bf16;
use infernix_ops::norm_rope::RmsEpilogue;

use crate::ablate::upload_ablate_cuts;
use crate::error::{ModelError, ModelResult};
use crate::gdn_layer::{GdnLayerState, GdnRunDims, run_gdn_layer};
use crate::gpu_exec::GpuExec;
use crate::kv_state::PagedKvLayer;
use crate::load_options::LoadOptions;
use crate::moe_dispatch::{MoeDispatchOptions, SharedMoeBranch, run_sparse_moe, run_swiglu_mlp};
use crate::qwen3_5_config::{FfnConfig, MixerKind, Qwen3_5Config, parse_qwen3_5_config};
use crate::qwen3_5_weights::{
    AttentionWeights, FfnWeights, MixerWeights, Qwen3_5Weights, bind_qwen3_5_weights,
};
use crate::weights_loader::ArtifactWeightStore;

/// Active GPU sequence state across all Qwen3.5 FullAttention and GDN layers.
pub struct Qwen3_5State {
    pub kv_layers: Vec<PagedKvLayer>,
    pub gdn_layers: Vec<GdnLayerState>,
    pub past_len: usize,
}

impl Qwen3_5State {
    pub fn reset(&mut self) -> ModelResult<()> {
        self.past_len = 0;
        for kv in &mut self.kv_layers {
            kv.reset()?;
        }
        for g in &mut self.gdn_layers {
            g.reset()?;
        }
        Ok(())
    }
}

/// Loaded Qwen3.5 Dense or MoE model ready for GPU inference.
pub struct Qwen3_5Model {
    pub config: Qwen3_5Config,
    pub store: ArtifactWeightStore,
    pub weights: Qwen3_5Weights,
    pub cache: KernelCache,
}

impl Qwen3_5Model {
    /// Opens a v3 `.infernix` artifact and uploads weights (+ optional LoRA / Ablate sidecar) to GPU.
    pub fn load(ctx: &CudaContext, path: &Path, opts: &LoadOptions) -> ModelResult<Self> {
        let reader = ArtifactReader::open(path)?;
        let dir = reader.directory().clone();
        let config = parse_qwen3_5_config(&dir, opts)?;
        let mut store = ArtifactWeightStore::load_all(ctx, &reader, &[])?;
        if let Some(lora_path) = &opts.lora {
            let lora = PeftLoraAdapter::load(lora_path)?;
            store.attach_peft_lora(ctx, &lora)?;
        }
        let cuts = if let Some(ab_path) = &opts.ablate {
            let side = AblateSidecar::load(ab_path, Some(config.text.num_hidden_layers as usize))?;
            upload_ablate_cuts(ctx, &side, config.text.num_hidden_layers as usize)?
        } else {
            Vec::new()
        };
        let weights = bind_qwen3_5_weights(&store, &dir, &config.text, cuts)?;
        Ok(Self {
            config,
            store,
            weights,
            cache: KernelCache::new(),
        })
    }

    pub fn new_state(&self, ctx: &CudaContext, max_seq_len: usize) -> ModelResult<Qwen3_5State> {
        let mut kv_layers = Vec::new();
        let mut gdn_layers = Vec::new();
        for &mk in &self.config.text.layer_types {
            match mk {
                MixerKind::FullAttention => {
                    let a = self.config.text.attention.unwrap();
                    kv_layers.push(PagedKvLayer::alloc(
                        ctx,
                        max_seq_len,
                        a.num_key_value_heads as usize,
                        a.head_dim as usize,
                    )?);
                }
                MixerKind::LinearAttention => {
                    let g = self.config.text.gdn.unwrap();
                    gdn_layers.push(GdnLayerState::alloc(
                        ctx,
                        g.conv_channels() as usize,
                        g.linear_num_value_heads as usize,
                        g.linear_key_head_dim as usize,
                        g.linear_value_head_dim as usize,
                    )?);
                }
            }
        }
        Ok(Qwen3_5State {
            kv_layers,
            gdn_layers,
            past_len: 0,
        })
    }

    /// Executes Qwen3.5 forward pass for `tokens` on GPU and returns `[tokens, vocab_size]` FP32 logits.
    pub fn forward(
        &self,
        ctx: &CudaContext,
        stream: &CudaStream,
        state: &mut Qwen3_5State,
        tokens: &[i32],
        positions_3d: Option<&[i32]>,
        apply_ablate: bool,
    ) -> ModelResult<Vec<f32>> {
        if tokens.is_empty() {
            return Err(ModelError::InvalidInput("empty token slice".into()));
        }
        let ex = GpuExec {
            cache: &self.cache,
            ctx,
            stream,
        };
        let t = tokens.len();
        let cfg = &self.config.text;
        let h = cfg.hidden_size as usize;

        let tok_dev = ex.upload_i32(tokens)?;
        let hidden = ex.alloc_bf16(t * h)?;
        embed_gather_bf16(
            ex.cache,
            ctx,
            stream,
            self.weights.token_embedding.direct_ptr()?,
            tok_dev.as_device_ptr(),
            hidden.as_device_ptr(),
            t,
            h,
            cfg.vocab_size as usize,
        )?;

        let pos1_dev = ex.upload_i32(
            &(state.past_len as i32..(state.past_len + t) as i32).collect::<Vec<_>>(),
        )?;
        let pos3_dev = match positions_3d {
            Some(p3) if p3.len() == 3 * t => Some(ex.upload_i32(p3)?),
            Some(_) => {
                return Err(ModelError::InvalidInput(
                    "positions_3d length != 3 * tokens".into(),
                ));
            }
            None => None,
        };

        let (normed, mix_out, ffn_out) = (
            ex.alloc_bf16(t * h)?,
            ex.alloc_bf16(t * h)?,
            ex.alloc_bf16(t * h)?,
        );
        for (layer_idx, layer) in self.weights.layers.iter().enumerate() {
            ex.rmsnorm(
                &hidden,
                layer.input_norm.direct_ptr()?,
                &normed,
                t,
                h,
                cfg.rms_norm_eps,
                RmsEpilogue::Offset,
            )?;
            let compact = cfg.compact_layer_indices[layer_idx] as usize;
            match &layer.mixer {
                MixerWeights::Attention(aw) => self.run_attention(
                    ex,
                    aw,
                    &mut state.kv_layers[compact],
                    &normed,
                    &pos1_dev,
                    pos3_dev.as_ref(),
                    state.past_len,
                    t,
                    &mix_out,
                )?,
                MixerWeights::Gdn(gw) => {
                    let g = cfg.gdn.unwrap();
                    let dims = GdnRunDims {
                        key_heads: g.linear_num_key_heads as usize,
                        key_dim: g.linear_key_head_dim as usize,
                        value_heads: g.linear_num_value_heads as usize,
                        value_dim: g.linear_value_head_dim as usize,
                        rms_norm_eps: cfg.rms_norm_eps,
                        a_direct: false,
                        sigmoid_gate: false,
                    };
                    run_gdn_layer(
                        ex,
                        gw,
                        &mut state.gdn_layers[compact],
                        dims,
                        &normed,
                        t,
                        &mix_out,
                    )?;
                }
            }
            ex.residual_add(&hidden, &mix_out, &hidden, t * h)?;
            if apply_ablate && let Some(cut) = &layer.ablate_cut {
                direction_cut_bf16(
                    ex.cache,
                    ctx,
                    stream,
                    hidden.as_device_ptr(),
                    cut.unit_dir_f32.as_device_ptr(),
                    t,
                    h,
                    cut.alpha,
                )?;
            }

            ex.rmsnorm(
                &hidden,
                layer.post_attention_norm.direct_ptr()?,
                &normed,
                t,
                h,
                cfg.rms_norm_eps,
                RmsEpilogue::Offset,
            )?;
            match (&layer.ffn, cfg.ffn) {
                (FfnWeights::Dense(mlp), FfnConfig::Dense(dc)) => {
                    run_swiglu_mlp(
                        ex.cache,
                        ctx,
                        stream,
                        normed.as_device_ptr(),
                        mlp,
                        t,
                        dc.intermediate_size as usize,
                        0.0,
                        0.0,
                        ffn_out.as_device_ptr(),
                    )?;
                }
                (FfnWeights::Moe(mw), FfnConfig::Moe(mc)) => {
                    let sh = SharedMoeBranch {
                        mlp: mw.shared.mlp.clone(),
                        score_gate: Some(mw.shared_score.clone()),
                    };
                    let opts = MoeDispatchOptions {
                        num_experts: mc.num_experts as usize,
                        top_k: mc.num_experts_per_tok as usize,
                        hidden_size: h,
                        intermediate_size: mc.moe_intermediate_size as usize,
                        use_sigmoid: false,
                        renorm: true,
                        route_scale: 1.0,
                        gate_softcap: 0.0,
                        up_softcap: 0.0,
                    };
                    run_sparse_moe(
                        ex.cache,
                        ctx,
                        stream,
                        normed.as_device_ptr(),
                        &mw.router,
                        None,
                        &mw.experts,
                        Some(&sh),
                        opts,
                        t,
                        ffn_out.as_device_ptr(),
                    )?;
                }
                _ => unreachable!("validated matching FFN weights/config"),
            }
            ex.residual_add(&hidden, &ffn_out, &hidden, t * h)?;
        }

        ex.rmsnorm(
            &hidden,
            self.weights.final_norm.direct_ptr()?,
            &normed,
            t,
            h,
            cfg.rms_norm_eps,
            RmsEpilogue::Offset,
        )?;
        let v = cfg.vocab_size as usize;
        let logits = ex.alloc_f32(t * v)?;
        ex.project_f32(&self.weights.output_head, &normed, t, &logits)?;
        state.past_len += t;
        ex.download_f32(&logits, t * v)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_attention(
        &self,
        ex: GpuExec<'_>,
        w: &AttentionWeights,
        kv: &mut PagedKvLayer,
        normed: &DeviceBuffer,
        pos1: &DeviceBuffer,
        pos3: Option<&DeviceBuffer>,
        past_len: usize,
        t: usize,
        out: &DeviceBuffer,
    ) -> ModelResult<()> {
        let cfg = &self.config.text;
        let a = cfg.attention.unwrap();
        let rc = cfg.rope_parameters.as_ref().unwrap();
        let (nh, nkv, hd) = (
            a.num_attention_heads as usize,
            a.num_key_value_heads as usize,
            a.head_dim as usize,
        );
        let (qw, kw) = (nh * hd, nkv * hd);

        let (q, k, gate, v) = (
            ex.alloc_bf16(t * qw)?,
            ex.alloc_bf16(t * kw)?,
            ex.alloc_bf16(t * qw)?,
            ex.alloc_bf16(t * kw)?,
        );
        ex.project(&w.query, normed, t, &q)?;
        ex.project(&w.key, normed, t, &k)?;
        ex.project(&w.gate, normed, t, &gate)?;
        ex.project(&w.value, normed, t, &v)?;

        ex.rmsnorm(
            &q,
            w.query_norm.direct_ptr()?,
            &q,
            t * nh,
            hd,
            cfg.rms_norm_eps,
            RmsEpilogue::Offset,
        )?;
        ex.rmsnorm(
            &k,
            w.key_norm.direct_ptr()?,
            &k,
            t * nkv,
            hd,
            cfg.rms_norm_eps,
            RmsEpilogue::Offset,
        )?;
        ex.apply_rope(
            pos1,
            pos3,
            &q,
            &k,
            t,
            nh,
            nkv,
            hd,
            rc.rotary_dim as usize,
            rc.rope_theta,
            rc.mrope_section,
        )?;

        let attn = ex.alloc_bf16(t * qw)?;
        kv.append_and_attend(
            ex.cache,
            ex.ctx,
            ex.stream,
            q.as_device_ptr(),
            k.as_device_ptr(),
            v.as_device_ptr(),
            attn.as_device_ptr(),
            past_len,
            t,
            nh,
            1.0 / (hd as f32).sqrt(),
            0,
            None,
        )?;
        ex.sigmoid_mul(&attn, &gate, &attn, t * qw)?;
        ex.project(&w.output, &attn, t, out)?;
        ex.stream.synchronize()?;
        Ok(())
    }
}
