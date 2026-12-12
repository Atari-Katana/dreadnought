//! GPU forward executor for Qwen4 models (`MOD-02`) with multi-stream
//! Hyper-Connections, PLE n-gram hashing, QSA/GQA Attention, GDN, and MoE.

use std::path::Path;

use infernix_artifact::peft_lora::PeftLoraAdapter;
use infernix_artifact::reader::ArtifactReader;
use infernix_core::cuda::{CudaContext, CudaStream, DeviceBuffer};
use infernix_core::kv_format::KvCacheStorage;
use infernix_ops::KernelCache;
use infernix_ops::norm_rope::RmsEpilogue;
use infernix_ops::stream_mix::{hc_gates_bf16, hc_mix_collapse_bf16, init_streams_bf16};

use crate::error::{ModelError, ModelResult};
use crate::forward_scratch::ForwardScratch;
use crate::gdn_layer::{GdnLayerState, GdnRunDims, run_gdn_layer};
use crate::gpu_exec::GpuExec;
use crate::kv_state::PagedKvLayer;
use crate::load_options::LoadOptions;
use crate::moe_dispatch::{MoeDispatchOptions, run_sparse_moe};
use crate::qwen4_config::{GateActivation, MixerKind, Qwen4Config, parse_qwen4_config};
use crate::qwen4_ngram::NgramHash;
use crate::qwen4_weights::{
    HyperConnectionWeights, PleWeights, Qwen4MixerWeights, Qwen4Weights, bcast_streams_q4,
    bind_qwen4_weights, gather_emb_q4, run_qsa_attention,
};
use crate::weights_loader::ArtifactWeightStore;

/// Active GPU sequence state for a running Qwen4 session.
pub struct Qwen4State {
    pub kv_layers: Vec<PagedKvLayer>,
    pub gdn_layers: Vec<GdnLayerState>,
    pub scratch: ForwardScratch,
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
        Self::load_from_reader(ctx, &reader, opts)
    }

    pub fn load_from_reader(
        ctx: &CudaContext,
        reader: &ArtifactReader,
        opts: &LoadOptions,
    ) -> ModelResult<Self> {
        let dir = reader.directory();
        let config = parse_qwen4_config(dir, opts)?;
        let ngram_hash = NgramHash::new(config.ple.ngram, config.ple.layer)?;
        let mut store = ArtifactWeightStore::load_all(ctx, reader, &[])?;
        if let Some(lora_path) = &opts.lora {
            let lora = PeftLoraAdapter::load(lora_path)?;
            store.attach_peft_lora(ctx, &lora)?;
        }
        let weights = bind_qwen4_weights(&store, dir, &config)?;
        Ok(Self {
            config,
            ngram_hash,
            store,
            weights,
            cache: KernelCache::new(),
        })
    }

    pub fn new_state(&self, ctx: &CudaContext, max_seq_len: usize) -> ModelResult<Qwen4State> {
        self.new_state_with_kv(ctx, max_seq_len, KvCacheStorage::BFloat16)
    }

    pub fn new_state_with_kv(
        &self,
        ctx: &CudaContext,
        max_seq_len: usize,
        storage: KvCacheStorage,
    ) -> ModelResult<Qwen4State> {
        let (a, g) = (self.config.attention, self.config.gdn);
        let (mut kv_layers, mut gdn_layers) = (Vec::new(), Vec::new());
        for &mk in &self.config.layer_types {
            match mk {
                MixerKind::Attention => kv_layers.push(PagedKvLayer::alloc_with_storage(
                    ctx,
                    max_seq_len,
                    a.kv_heads as usize,
                    a.head_dim as usize,
                    storage,
                )?),
                MixerKind::Gdn => gdn_layers.push(GdnLayerState::alloc(
                    ctx,
                    g.conv_channels() as usize,
                    g.value_heads as usize,
                    g.key_head_dim as usize,
                    g.value_head_dim as usize,
                )?),
            }
        }
        Ok(Qwen4State {
            kv_layers,
            gdn_layers,
            scratch: ForwardScratch::new(ctx)?,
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
        self.forward_impl(ctx, stream, state, tokens, false, true)
    }

    /// Executes Qwen4 forward pass returning only the final token's `[vocab]` FP32 logits.
    pub fn forward_last(
        &self,
        ctx: &CudaContext,
        stream: &CudaStream,
        state: &mut Qwen4State,
        tokens: &[i32],
    ) -> ModelResult<Vec<f32>> {
        self.forward_impl(ctx, stream, state, tokens, true, true)
    }

    /// Executes Qwen4 forward pass updating KV/GDN/history state while skipping `output_head`.
    pub fn forward_skip_logits(
        &self,
        ctx: &CudaContext,
        stream: &CudaStream,
        state: &mut Qwen4State,
        tokens: &[i32],
    ) -> ModelResult<()> {
        let _ = self.forward_impl(ctx, stream, state, tokens, true, false)?;
        Ok(())
    }

    fn forward_impl(
        &self,
        ctx: &CudaContext,
        stream: &CudaStream,
        state: &mut Qwen4State,
        tokens: &[i32],
        last_only: bool,
        emit_logits: bool,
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
        gather_emb_q4(
            ex,
            &self.weights.token_embedding,
            &tok_dev,
            &hidden0,
            [t, h, self.config.vocab_size as usize],
        )?;
        let streams_buf = ex.alloc_bf16(t * sh)?;
        let (h0p, sbp) = (hidden0.as_device_ptr(), streams_buf.as_device_ptr());
        init_streams_bf16(ex.cache, ctx, stream, h0p, sbp, t, s, h)?;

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
                [&streams_buf, &x_in],
                Some(&inject_buf),
                t,
            )?;
            let compact = self.config.compact_layer_indices[layer_idx] as usize;
            match &layer.mixer {
                Qwen4MixerWeights::Attention(aw) => {
                    run_qsa_attention(
                        ex,
                        &self.config,
                        aw,
                        &mut state.kv_layers[compact],
                        &x_in,
                        &pos1,
                        state.past_len,
                        t,
                        &y_out,
                    )?;
                }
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
                        &mut state.scratch,
                        dims,
                        x_in.as_device_ptr(),
                        t,
                        y_out.as_device_ptr(),
                    )?;
                }
            }
            bcast_streams_q4(ex, &y_out, &inject_buf, &streams_buf, [t, s, h])?;

            self.run_hc_mix(
                ex,
                &layer.mlp_hc,
                [&streams_buf, &x_in],
                Some(&inject_buf),
                t,
            )?;
            let mut sh_branch = layer.moe.shared.clone();
            sh_branch.score_gate = Some(layer.moe.shared_score.clone());
            let mc = self.config.moe;
            let moe_opts = MoeDispatchOptions {
                num_experts: mc.experts as usize,
                top_k: mc.top_k as usize,
                hidden_size: h,
                intermediate_size: mc.intermediate as usize,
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
            bcast_streams_q4(ex, &y_out, &inject_buf, &streams_buf, [t, s, h])?;
        }

        if !emit_logits {
            state.token_history.extend_from_slice(tokens);
            state.past_len += t;
            return Ok(Vec::new());
        }
        let rows = if last_only { 1 } else { t };
        let (x_src, off) = if last_only && t > 1 {
            (&streams_buf, 0usize) // mix only last token below
        } else {
            (&x_in, 0usize)
        };
        let _ = (x_src, off);
        let final_in = if last_only && t > 1 {
            let last_streams = streams_buf.as_device_ptr() + ((t - 1) * sh * 2) as u64;
            let row_slice = DeviceBuffer::alloc(ctx, sh * 2)?;
            let drv = infernix_core::cuda::CudaDriver::global()?;
            let rc = unsafe {
                (drv.cu_memcpy_d_to_d_async)(
                    row_slice.as_device_ptr(),
                    last_streams,
                    sh * 2,
                    stream.raw(),
                )
            };
            drv.check(rc, "cuMemcpyDtoDAsync_v2")?;
            self.run_hc_mix(ex, &self.weights.final_mixer, [&row_slice, &x_in], None, 1)?;
            &x_in
        } else {
            self.run_hc_mix(
                ex,
                &self.weights.final_mixer,
                [&streams_buf, &x_in],
                None,
                t,
            )?;
            &x_in
        };
        let v = self.config.vocab_size as usize;
        let logits = ex.alloc_f32(rows * v)?;
        ex.project_f32(&self.weights.output_head, final_in, rows, &logits)?;
        state.token_history.extend_from_slice(tokens);
        state.past_len += t;
        ex.download_f32(&logits, rows * v)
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
            gather_emb_q4(ex, table, &id_dev, &head_tmp, [t, hw, table_rows])?;
            ex.scatter_2d(&head_tmp, &embed_buf, t, hw, ed, head * hw)?;
        }
        let val_proj = ex.alloc_bf16(t * h)?;
        ex.project(&ple.value_projection, &embed_buf, t, &val_proj)?;
        let ones_raw: Vec<u8> = (0..t * s).flat_map(|_| 1.0f32.to_le_bytes()).collect();
        let mut inj = DeviceBuffer::alloc(ex.ctx, ones_raw.len())?;
        inj.copy_from_host(&ones_raw)?;
        bcast_streams_q4(ex, &val_proj, &inj, streams, [t, s, h])?;
        ex.stream.synchronize()?;
        Ok(())
    }

    fn run_hc_mix(
        &self,
        ex: GpuExec<'_>,
        hc: &HyperConnectionWeights,
        bufs: [&DeviceBuffer; 2],
        inject_out: Option<&DeviceBuffer>,
        t: usize,
    ) -> ModelResult<()> {
        let [streams, x_out] = bufs;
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
        let inj_p = inject_out.map(DeviceBuffer::as_device_ptr);
        let (zp, mp) = (z.as_device_ptr(), mix.as_device_ptr());
        hc_gates_bf16(ex.cache, ex.ctx, ex.stream, zp, mp, inj_p, t, rank, s)?;
        let up = ex.alloc_bf16(t * sh)?;
        ex.project(&hc.up, &mix, t, &up)?;
        let (upp, rnp, xop) = (
            up.as_device_ptr(),
            rn.as_device_ptr(),
            x_out.as_device_ptr(),
        );
        hc_mix_collapse_bf16(ex.cache, ex.ctx, ex.stream, upp, rnp, xop, t, s, h)?;
        ex.stream.synchronize()?;
        Ok(())
    }
}
