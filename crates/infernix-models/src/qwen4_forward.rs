//! GPU forward executor for Qwen4 models (`MOD-02`) with multi-stream
//! Hyper-Connections, PLE n-gram hashing, QSA/GQA Attention, GDN, and MoE.

use std::path::Path;

use infernix_artifact::peft_lora::PeftLoraAdapter;
use infernix_artifact::reader::ArtifactReader;
use infernix_core::cuda::{CudaContext, CudaStream, DeviceBuffer};
use infernix_ops::KernelCache;
use infernix_ops::elementwise::embed_gather_bf16;
use infernix_ops::norm_rope::RmsEpilogue;
use infernix_ops::stream_mix::{
    broadcast_streams_bf16, hc_gates_bf16, hc_mix_collapse_bf16, init_streams_bf16,
};

use crate::error::{ModelError, ModelResult};
use crate::gdn_layer::{GdnLayerState, GdnRunDims, run_gdn_layer};
use crate::gpu_exec::GpuExec;
use crate::kv_state::PagedKvLayer;
use crate::load_options::LoadOptions;
use crate::moe_dispatch::{MoeDispatchOptions, run_sparse_moe};
use crate::qwen4_config::{GateActivation, MixerKind, Qwen4Config, parse_qwen4_config};
use crate::qwen4_ngram::NgramHash;
use crate::qwen4_weights::{
    HyperConnectionWeights, PleWeights, QsaAttentionWeights, Qwen4MixerWeights, Qwen4Weights,
    bind_qwen4_weights,
};
use crate::weights_loader::ArtifactWeightStore;

/// Active GPU sequence state for a running Qwen4 session.
pub struct Qwen4State {
    pub kv_layers: Vec<PagedKvLayer>,
    pub gdn_layers: Vec<GdnLayerState>,
    pub token_history: Vec<i32>,
    pub past_len: usize,
}

impl Qwen4State {
    pub fn reset(&mut self) -> ModelResult<()> {
        self.past_len = 0;
        self.token_history.clear();
        for kv in &mut self.kv_layers {
            kv.reset()?;
        }
        for g in &mut self.gdn_layers {
            g.reset()?;
        }
        Ok(())
    }
}

/// Loaded Qwen4 model ready for GPU inference.
pub struct Qwen4Model {
    pub config: Qwen4Config,
    pub ngram_hash: NgramHash,
    pub store: ArtifactWeightStore,
    pub weights: Qwen4Weights,
    pub cache: KernelCache,
}

impl Qwen4Model {
    pub fn load(ctx: &CudaContext, path: &Path, opts: &LoadOptions) -> ModelResult<Self> {
        let reader = ArtifactReader::open(path)?;
        let dir = reader.directory().clone();
        let config = parse_qwen4_config(&dir, opts)?;
        let ngram_hash = NgramHash::new(config.ple.ngram, config.ple.layer)?;
        let mut store = ArtifactWeightStore::load_all(ctx, &reader, &[])?;
        if let Some(lora_path) = &opts.lora {
            let lora = PeftLoraAdapter::load(lora_path)?;
            store.attach_peft_lora(ctx, &lora)?;
        }
        let weights = bind_qwen4_weights(&store, &dir, &config)?;
        Ok(Self {
            config,
            ngram_hash,
            store,
            weights,
            cache: KernelCache::new(),
        })
    }

    pub fn new_state(&self, ctx: &CudaContext, max_seq_len: usize) -> ModelResult<Qwen4State> {
        let mut kv_layers = Vec::new();
        let mut gdn_layers = Vec::new();
        for &mk in &self.config.layer_types {
            match mk {
                MixerKind::Attention => kv_layers.push(PagedKvLayer::alloc(
                    ctx,
                    max_seq_len,
                    self.config.attention.kv_heads as usize,
                    self.config.attention.head_dim as usize,
                )?),
                MixerKind::Gdn => gdn_layers.push(GdnLayerState::alloc(
                    ctx,
                    self.config.gdn.conv_channels() as usize,
                    self.config.gdn.value_heads as usize,
                    self.config.gdn.key_head_dim as usize,
                    self.config.gdn.value_head_dim as usize,
                )?),
            }
        }
        Ok(Qwen4State {
            kv_layers,
            gdn_layers,
            token_history: Vec::new(),
            past_len: 0,
        })
    }

    /// Executes Qwen4 forward pass (`embed -> S-stream HC stack + PLE + QSA/GDN + MoE -> lm_head`).
    pub fn forward(
        &self,
        ctx: &CudaContext,
        stream: &CudaStream,
        state: &mut Qwen4State,
        tokens: &[i32],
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
        let (h, s, sh) = (
            self.config.hidden_size as usize,
            self.config.hc.streams as usize,
            (self.config.hc.streams * self.config.hidden_size) as usize,
        );

        let tok_dev = ex.upload_i32(tokens)?;
        let hidden0 = ex.alloc_bf16(t * h)?;
        embed_gather_bf16(
            ex.cache,
            ctx,
            stream,
            self.weights.token_embedding.direct_ptr()?,
            tok_dev.as_device_ptr(),
            hidden0.as_device_ptr(),
            t,
            h,
            self.config.vocab_size as usize,
        )?;
        let streams_buf = ex.alloc_bf16(t * sh)?;
        init_streams_bf16(
            ex.cache,
            ctx,
            stream,
            hidden0.as_device_ptr(),
            streams_buf.as_device_ptr(),
            t,
            s,
            h,
        )?;

        let pos1 = ex.upload_i32(
            &(state.past_len as i32..(state.past_len + t) as i32).collect::<Vec<_>>(),
        )?;
        let x_in = ex.alloc_bf16(t * h)?;
        let y_out = ex.alloc_bf16(t * h)?;
        let inject_buf = ex.alloc_f32(t * s)?;

        for (layer_idx, layer) in self.weights.layers.iter().enumerate() {
            if let Some(ple) = &layer.ple {
                self.run_ple_inject(ex, ple, state, tokens, &streams_buf, t, s, h)?;
            }
            self.run_hc_mix(
                ex,
                &layer.attn_hc,
                &streams_buf,
                &x_in,
                Some(&inject_buf),
                t,
            )?;
            let compact = self.config.compact_layer_indices[layer_idx] as usize;
            match &layer.mixer {
                Qwen4MixerWeights::Attention(aw) => self.run_attention(
                    ex,
                    aw,
                    &mut state.kv_layers[compact],
                    &x_in,
                    &pos1,
                    state.past_len,
                    t,
                    &y_out,
                )?,
                Qwen4MixerWeights::Gdn(gw) => {
                    let g = self.config.gdn;
                    let dims = GdnRunDims {
                        key_heads: g.key_heads as usize,
                        key_dim: g.key_head_dim as usize,
                        value_heads: g.value_heads as usize,
                        value_dim: g.value_head_dim as usize,
                        rms_norm_eps: self.config.rms_norm_eps,
                        a_direct: g.a_direct,
                        sigmoid_gate: g.output_gate == GateActivation::Sigmoid,
                    };
                    run_gdn_layer(
                        ex,
                        gw,
                        &mut state.gdn_layers[compact],
                        dims,
                        &x_in,
                        t,
                        &y_out,
                    )?;
                }
            }
            broadcast_streams_bf16(
                ex.cache,
                ctx,
                stream,
                y_out.as_device_ptr(),
                inject_buf.as_device_ptr(),
                streams_buf.as_device_ptr(),
                t,
                s,
                h,
            )?;

            self.run_hc_mix(ex, &layer.mlp_hc, &streams_buf, &x_in, Some(&inject_buf), t)?;
            let mut sh_branch = layer.moe.shared.clone();
            sh_branch.score_gate = Some(layer.moe.shared_score.clone());
            let moe_opts = MoeDispatchOptions {
                num_experts: self.config.moe.experts as usize,
                top_k: self.config.moe.top_k as usize,
                hidden_size: h,
                intermediate_size: self.config.moe.intermediate as usize,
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
                x_in.as_device_ptr(),
                &layer.moe.router,
                None,
                &layer.moe.experts,
                Some(&sh_branch),
                moe_opts,
                t,
                y_out.as_device_ptr(),
            )?;
            broadcast_streams_bf16(
                ex.cache,
                ctx,
                stream,
                y_out.as_device_ptr(),
                inject_buf.as_device_ptr(),
                streams_buf.as_device_ptr(),
                t,
                s,
                h,
            )?;
        }

        self.run_hc_mix(ex, &self.weights.final_mixer, &streams_buf, &x_in, None, t)?;
        let v = self.config.vocab_size as usize;
        let logits = ex.alloc_f32(t * v)?;
        ex.project_f32(&self.weights.output_head, &x_in, t, &logits)?;
        state.token_history.extend_from_slice(tokens);
        state.past_len += t;
        ex.download_f32(&logits, t * v)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_ple_inject(
        &self,
        ex: GpuExec<'_>,
        ple: &PleWeights,
        state: &Qwen4State,
        tokens: &[i32],
        streams: &DeviceBuffer,
        t: usize,
        s: usize,
        h: usize,
    ) -> ModelResult<()> {
        let Some(table) = &ple.ngram_table else {
            return Ok(());
        };
        let n_ctx = self.config.ple.ngram.ngram_size as usize;
        let mut hist = vec![self.config.eos_token_id; n_ctx - 1];
        hist.extend_from_slice(&state.token_history);
        hist.extend_from_slice(tokens);
        let row_ids = self.ngram_hash.row_ids(&hist, t)?;
        let n_heads = self.ngram_hash.heads();
        let hw = self.config.ple.head_width() as usize;
        let ed = self.config.ple.embed_dim as usize;
        let (table_rows, _) = table.dims_2d()?;

        let embed_buf = ex.alloc_bf16(t * ed)?;
        let head_tmp = ex.alloc_bf16(t * hw)?;
        for head in 0..n_heads {
            let head_ids: Vec<i32> = (0..t)
                .map(|tok| row_ids[tok * n_heads + head] as i32)
                .collect();
            let id_dev = ex.upload_i32(&head_ids)?;
            embed_gather_bf16(
                ex.cache,
                ex.ctx,
                ex.stream,
                table.direct_ptr()?,
                id_dev.as_device_ptr(),
                head_tmp.as_device_ptr(),
                t,
                hw,
                table_rows,
            )?;
            ex.scatter_2d(&head_tmp, &embed_buf, t, hw, ed, head * hw)?;
        }
        let val_proj = ex.alloc_bf16(t * h)?;
        ex.project(&ple.value_projection, &embed_buf, t, &val_proj)?;
        let mut ones_raw = vec![0u8; t * s * 4];
        let one_bytes = 1.0f32.to_le_bytes();
        for ch in ones_raw.chunks_exact_mut(4) {
            ch.copy_from_slice(&one_bytes);
        }
        let mut inj = DeviceBuffer::alloc(ex.ctx, ones_raw.len())?;
        inj.copy_from_host(&ones_raw)?;
        broadcast_streams_bf16(
            ex.cache,
            ex.ctx,
            ex.stream,
            val_proj.as_device_ptr(),
            inj.as_device_ptr(),
            streams.as_device_ptr(),
            t,
            s,
            h,
        )?;
        ex.stream.synchronize()?;
        Ok(())
    }

    fn run_hc_mix(
        &self,
        ex: GpuExec<'_>,
        hc: &HyperConnectionWeights,
        streams: &DeviceBuffer,
        x_out: &DeviceBuffer,
        inject_out: Option<&DeviceBuffer>,
        t: usize,
    ) -> ModelResult<()> {
        let h = self.config.hidden_size as usize;
        let s = self.config.hc.streams as usize;
        let rank = self.config.hc.rank as usize;
        let sh = s * h;

        let rn = ex.alloc_bf16(t * sh)?;
        let s_tmp = ex.alloc_bf16(t * h)?;
        let norm_base = hc.norm.direct_ptr()?;
        for s_idx in 0..s {
            ex.slice_2d(streams, &s_tmp, t, sh, h, s_idx * h)?;
            ex.rmsnorm(
                &s_tmp,
                norm_base + ((s_idx * h * 2) as u64),
                &s_tmp,
                t,
                h,
                self.config.rms_norm_eps,
                RmsEpilogue::Offset,
            )?;
            ex.scatter_2d(&s_tmp, &rn, t, h, sh, s_idx * h)?;
        }

        let z_rows = rank + if inject_out.is_some() { s } else { 0 };
        let z = ex.alloc_bf16(t * z_rows)?;
        let down_out = ex.alloc_bf16(t * rank)?;
        ex.project(&hc.down, &rn, t, &down_out)?;
        ex.scatter_2d(&down_out, &z, t, rank, z_rows, 0)?;
        if let Some(iw) = &hc.inject
            && inject_out.is_some()
        {
            let inj_raw = ex.alloc_bf16(t * s)?;
            ex.project(iw, &rn, t, &inj_raw)?;
            ex.scatter_2d(&inj_raw, &z, t, s, z_rows, rank)?;
        }

        let mix = ex.alloc_bf16(t * rank)?;
        hc_gates_bf16(
            ex.cache,
            ex.ctx,
            ex.stream,
            z.as_device_ptr(),
            mix.as_device_ptr(),
            inject_out.map(|b| b.as_device_ptr()),
            t,
            rank,
            s,
        )?;
        let up = ex.alloc_bf16(t * sh)?;
        ex.project(&hc.up, &mix, t, &up)?;
        hc_mix_collapse_bf16(
            ex.cache,
            ex.ctx,
            ex.stream,
            up.as_device_ptr(),
            rn.as_device_ptr(),
            x_out.as_device_ptr(),
            t,
            s,
            h,
        )?;
        ex.stream.synchronize()?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_attention(
        &self,
        ex: GpuExec<'_>,
        w: &QsaAttentionWeights,
        kv: &mut PagedKvLayer,
        x_in: &DeviceBuffer,
        pos1: &DeviceBuffer,
        past_len: usize,
        t: usize,
        out: &DeviceBuffer,
    ) -> ModelResult<()> {
        let a = self.config.attention;
        let (nh, nkv, hd) = (a.heads as usize, a.kv_heads as usize, a.head_dim as usize);
        let (qw, kw) = (nh * hd, nkv * hd);
        let (q, k, gate, v) = (
            ex.alloc_bf16(t * qw)?,
            ex.alloc_bf16(t * kw)?,
            ex.alloc_bf16(t * qw)?,
            ex.alloc_bf16(t * kw)?,
        );
        ex.project(&w.query, x_in, t, &q)?;
        ex.project(&w.key, x_in, t, &k)?;
        ex.project(&w.gate, x_in, t, &gate)?;
        ex.project(&w.value, x_in, t, &v)?;
        ex.rmsnorm(
            &q,
            w.query_norm.direct_ptr()?,
            &q,
            t * nh,
            hd,
            self.config.rms_norm_eps,
            RmsEpilogue::Offset,
        )?;
        ex.rmsnorm(
            &k,
            w.key_norm.direct_ptr()?,
            &k,
            t * nkv,
            hd,
            self.config.rms_norm_eps,
            RmsEpilogue::Offset,
        )?;
        ex.apply_rope(
            pos1,
            None,
            &q,
            &k,
            t,
            nh,
            nkv,
            hd,
            self.config.rope.rotary_dim as usize,
            self.config.rope.theta,
            self.config.rope.mrope_section,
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
