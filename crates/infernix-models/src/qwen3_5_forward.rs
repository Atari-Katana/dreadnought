//! GPU forward executor for Qwen3.5 Dense & MoE models (`MOD-01`).

use std::path::Path;

use infernix_artifact::ablate_sidecar::AblateSidecar;
use infernix_artifact::peft_lora::PeftLoraAdapter;
use infernix_artifact::reader::ArtifactReader;
use infernix_core::cuda::{CudaContext, CudaStream};
use infernix_core::host_system::query_vram_budget;
use infernix_core::kv_format::KvCacheStorage;
use infernix_ops::KernelCache;
use infernix_ops::adapters::direction_cut_bf16;
use infernix_ops::norm_rope::{RmsEpilogue, rmsnorm_bf16};

use crate::ablate::upload_ablate_cuts;
use crate::error::{ModelError, ModelResult};
use crate::forward_scratch::ForwardScratch;
use crate::gdn_layer::{GdnLayerState, GdnRunDims, run_gdn_layer};
use crate::gpu_exec::GpuExec;
use crate::kv_state::PagedKvLayer;
use crate::load_options::LoadOptions;
use crate::moe_dispatch::{
    MoeDispatchOptions, SharedMoeBranch, run_sparse_moe, run_swiglu_mlp_fused,
};
use crate::qwen3_5_config::{FfnConfig, MixerKind, Qwen3_5Config, parse_qwen3_5_config};
use crate::qwen3_5_weights::{
    AttentionWeights, FfnWeights, MixerWeights, Qwen3_5Weights, bind_qwen3_5_weights,
};
use crate::weight_placement::{gather_embeddings_bf16, plan_text_weight_placement};
use crate::weights_loader::ArtifactWeightStore;

/// Active GPU sequence state across all Qwen3.5 FullAttention and GDN layers.
pub struct Qwen3_5State {
    pub kv_layers: Vec<PagedKvLayer>,
    pub gdn_layers: Vec<GdnLayerState>,
    pub scratch: ForwardScratch,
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
        let vram_free = query_vram_budget(ctx)
            .map(|b| b.device_free)
            .unwrap_or(u64::MAX);
        let placement =
            plan_text_weight_placement(&dir, vram_free, opts.vision, opts.embedding_host);
        let skip: &[&str] = if opts.vision { &[] } else { &["vision/"] };
        let host_id_storage = placement.embed_object_id.as_deref();
        let host_ids: Vec<&str> = host_id_storage.into_iter().collect();
        let mut store = ArtifactWeightStore::load_with_options(ctx, &reader, &[], skip, &host_ids)?;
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
        self.new_state_with_kv(ctx, max_seq_len, KvCacheStorage::BFloat16)
    }

    pub fn new_state_with_kv(
        &self,
        ctx: &CudaContext,
        max_seq_len: usize,
        storage: KvCacheStorage,
    ) -> ModelResult<Qwen3_5State> {
        let mut kv_layers = Vec::new();
        let mut gdn_layers = Vec::new();
        for &mk in &self.config.text.layer_types {
            match mk {
                MixerKind::FullAttention => {
                    let a = self.config.text.attention.unwrap();
                    kv_layers.push(PagedKvLayer::alloc_with_storage(
                        ctx,
                        max_seq_len,
                        a.num_key_value_heads as usize,
                        a.head_dim as usize,
                        storage,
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
            scratch: ForwardScratch::new(ctx)?,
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
        self.forward_impl(
            ctx,
            stream,
            state,
            tokens,
            positions_3d,
            apply_ablate,
            false,
        )
    }

    /// Executes Qwen3.5 forward pass returning only the final token's `[vocab_size]` FP32 logits.
    pub fn forward_last(
        &self,
        ctx: &CudaContext,
        stream: &CudaStream,
        state: &mut Qwen3_5State,
        tokens: &[i32],
        positions_3d: Option<&[i32]>,
        apply_ablate: bool,
    ) -> ModelResult<Vec<f32>> {
        self.forward_impl(ctx, stream, state, tokens, positions_3d, apply_ablate, true)
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_impl(
        &self,
        ctx: &CudaContext,
        stream: &CudaStream,
        state: &mut Qwen3_5State,
        tokens: &[i32],
        positions_3d: Option<&[i32]>,
        apply_ablate: bool,
        last_only: bool,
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
        let logits_rows = if last_only { 1 } else { t };
        let cfg = &self.config.text;
        let (h, v) = (cfg.hidden_size as usize, cfg.vocab_size as usize);
        let sc = &mut state.scratch;
        sc.ensure_forward_with_logits(ctx, stream, t, logits_rows, h, v)?;
        gather_embeddings_bf16(
            ex.cache,
            ctx,
            stream,
            &self.weights.token_embedding,
            tokens,
            &mut sc.tok_i32,
            &mut sc.hidden_bf16,
            h,
            v,
        )?;

        let pos_vec: Vec<i32> = (state.past_len as i32..(state.past_len + t) as i32).collect();
        ForwardScratch::upload_i32(&mut sc.pos1_i32, ctx, stream, &pos_vec)?;
        let has_pos3 = match positions_3d {
            Some(p3) if p3.len() == 3 * t => {
                ForwardScratch::upload_i32(&mut sc.pos3_i32, ctx, stream, p3)?;
                true
            }
            Some(_) => {
                return Err(ModelError::InvalidInput(
                    "positions_3d length != 3 * tokens".into(),
                ));
            }
            None => false,
        };

        for (layer_idx, layer) in self.weights.layers.iter().enumerate() {
            ex.rmsnorm(
                &sc.hidden_bf16,
                layer.input_norm.direct_ptr()?,
                &sc.normed_bf16,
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
                    sc,
                    has_pos3,
                    state.past_len,
                    t,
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
                        &sc.normed_bf16,
                        t,
                        &sc.mix_out_bf16,
                    )?;
                }
            }
            ex.residual_add(&sc.hidden_bf16, &sc.mix_out_bf16, &sc.hidden_bf16, t * h)?;
            if apply_ablate && let Some(cut) = &layer.ablate_cut {
                direction_cut_bf16(
                    ex.cache,
                    ctx,
                    stream,
                    sc.hidden_bf16.as_device_ptr(),
                    cut.unit_dir_f32.as_device_ptr(),
                    t,
                    h,
                    cut.alpha,
                )?;
            }

            ex.rmsnorm(
                &sc.hidden_bf16,
                layer.post_attention_norm.direct_ptr()?,
                &sc.normed_bf16,
                t,
                h,
                cfg.rms_norm_eps,
                RmsEpilogue::Offset,
            )?;
            match (&layer.ffn, cfg.ffn) {
                (FfnWeights::Dense(mlp), FfnConfig::Dense(dc)) => {
                    let added = run_swiglu_mlp_fused(
                        ex.cache,
                        ctx,
                        stream,
                        sc.normed_bf16.as_device_ptr(),
                        mlp,
                        t,
                        dc.intermediate_size as usize,
                        0.0,
                        0.0,
                        &mut sc.mlp_gate_bf16,
                        &mut sc.mlp_up_bf16,
                        &mut sc.mlp_act_bf16,
                        sc.ffn_out_bf16.as_device_ptr(),
                        Some(sc.hidden_bf16.as_device_ptr()),
                    )?;
                    if !added {
                        ex.residual_add(&sc.hidden_bf16, &sc.ffn_out_bf16, &sc.hidden_bf16, t * h)?;
                    }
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
                        sc.normed_bf16.as_device_ptr(),
                        &mw.router,
                        None,
                        &mw.experts,
                        Some(&sh),
                        opts,
                        t,
                        sc.ffn_out_bf16.as_device_ptr(),
                    )?;
                    ex.residual_add(&sc.hidden_bf16, &sc.ffn_out_bf16, &sc.hidden_bf16, t * h)?;
                }
                _ => unreachable!("validated matching FFN weights/config"),
            }
        }

        if last_only && t > 1 {
            let last_hidden_ptr = sc.hidden_bf16.as_device_ptr() + ((t - 1) * h * 2) as u64;
            rmsnorm_bf16(
                ex.cache,
                ctx,
                stream,
                last_hidden_ptr,
                self.weights.final_norm.direct_ptr()?,
                None,
                sc.normed_bf16.as_device_ptr(),
                1,
                h,
                cfg.rms_norm_eps,
                RmsEpilogue::Offset,
            )?;
        } else {
            ex.rmsnorm(
                &sc.hidden_bf16,
                self.weights.final_norm.direct_ptr()?,
                &sc.normed_bf16,
                t,
                h,
                cfg.rms_norm_eps,
                RmsEpilogue::Offset,
            )?;
        }
        ex.project_f32(
            &self.weights.output_head,
            &sc.normed_bf16,
            logits_rows,
            &sc.logits_f32,
        )?;
        state.past_len += t;
        ex.download_f32(&state.scratch.logits_f32, logits_rows * v)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_attention(
        &self,
        ex: GpuExec<'_>,
        w: &AttentionWeights,
        kv: &mut PagedKvLayer,
        sc: &mut ForwardScratch,
        has_pos3: bool,
        past_len: usize,
        t: usize,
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
        sc.ensure_attn(ex.ctx, ex.stream, t, qw, kw)?;

        ex.project(&w.query, &sc.normed_bf16, t, &sc.q_bf16)?;
        ex.project(&w.key, &sc.normed_bf16, t, &sc.k_bf16)?;
        ex.project(&w.gate, &sc.normed_bf16, t, &sc.gate_bf16)?;
        ex.project(&w.value, &sc.normed_bf16, t, &sc.v_bf16)?;

        ex.rmsnorm(
            &sc.q_bf16,
            w.query_norm.direct_ptr()?,
            &sc.q_bf16,
            t * nh,
            hd,
            cfg.rms_norm_eps,
            RmsEpilogue::Offset,
        )?;
        ex.rmsnorm(
            &sc.k_bf16,
            w.key_norm.direct_ptr()?,
            &sc.k_bf16,
            t * nkv,
            hd,
            cfg.rms_norm_eps,
            RmsEpilogue::Offset,
        )?;
        ex.apply_rope(
            &sc.pos1_i32,
            has_pos3.then_some(&sc.pos3_i32),
            &sc.q_bf16,
            &sc.k_bf16,
            t,
            nh,
            nkv,
            hd,
            rc.rotary_dim as usize,
            rc.rope_theta,
            rc.mrope_section,
        )?;

        kv.append_and_attend(
            ex.cache,
            ex.ctx,
            ex.stream,
            sc.q_bf16.as_device_ptr(),
            sc.k_bf16.as_device_ptr(),
            sc.v_bf16.as_device_ptr(),
            sc.attn_bf16.as_device_ptr(),
            past_len,
            t,
            nh,
            1.0 / (hd as f32).sqrt(),
            0,
            None,
        )?;
        ex.sigmoid_mul(&sc.attn_bf16, &sc.gate_bf16, &sc.attn_bf16, t * qw)?;
        ex.project(&w.output, &sc.attn_bf16, t, &sc.mix_out_bf16)
    }
}
