//! GPU forward executor for Inkling 2 Loop models (`MOD-03`).

use std::path::Path;

use infernix_artifact::peft_lora::PeftLoraAdapter;
use infernix_artifact::reader::ArtifactReader;
use infernix_core::cuda::{CudaContext, CudaDriver, CudaStream, DeviceBuffer};
use infernix_core::kv_format::KvCacheStorage;
use infernix_ops::KernelCache;
use infernix_ops::adapters::tanh_softcap_f32;
use infernix_ops::elementwise::embed_gather_bf16;
use infernix_ops::norm_rope::{RmsEpilogue, rmsnorm_bf16};
use infernix_ops::stream_mix::block_residual_mix_bf16;

use crate::error::{ModelError, ModelResult};
use crate::gpu_exec::GpuExec;
use crate::inkling2_config::{AttentionKind, Inkling2Config, parse_inkling2_config};
use crate::inkling2_weights::{Inkling2Weights, apply_message_gate, bind_inkling2_weights};
use crate::kv_state::PagedKvLayer;
use crate::load_options::LoadOptions;
use crate::moe_dispatch::{MoeDispatchOptions, run_sparse_moe};
use crate::weights_loader::{ArtifactWeightStore, DeviceWeight};

/// Active per-visit KV cache sequence state for an Inkling 2 model.
pub struct Inkling2State {
    pub kv_layers: Vec<PagedKvLayer>,
    pub past_len: usize,
}

impl Inkling2State {
    pub fn reset(&mut self) -> ModelResult<()> {
        self.past_len = 0;
        for kv in &mut self.kv_layers {
            kv.reset()?;
        }
        Ok(())
    }
}

/// Loaded Inkling 2 Loop model ready for GPU execution.
pub struct Inkling2Model {
    pub config: Inkling2Config,
    pub store: ArtifactWeightStore,
    pub weights: Inkling2Weights,
    pub cache: KernelCache,
}

impl Inkling2Model {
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
        let config = parse_inkling2_config(dir, opts)?;
        let mut store = ArtifactWeightStore::load_all(ctx, reader, &[])?;
        if let Some(lora_path) = &opts.lora {
            let lora = PeftLoraAdapter::load(lora_path)?;
            store.attach_peft_lora(ctx, &lora)?;
        }
        let weights = bind_inkling2_weights(&store, dir, &config.text)?;
        Ok(Self {
            config,
            store,
            weights,
            cache: KernelCache::new(),
        })
    }

    pub fn new_state(&self, ctx: &CudaContext, max_seq_len: usize) -> ModelResult<Inkling2State> {
        self.new_state_with_kv(ctx, max_seq_len, KvCacheStorage::BFloat16)
    }

    pub fn new_state_with_kv(
        &self,
        ctx: &CudaContext,
        max_seq_len: usize,
        storage: KvCacheStorage,
    ) -> ModelResult<Inkling2State> {
        let visits = self.config.text.visits() as usize;
        let mut kv_layers = Vec::with_capacity(visits);
        for _ in 0..visits {
            kv_layers.push(PagedKvLayer::alloc_with_storage(
                ctx,
                max_seq_len,
                self.config.text.kv_heads as usize,
                self.config.text.head_dim as usize,
                storage,
            )?);
        }
        Ok(Inkling2State {
            kv_layers,
            past_len: 0,
        })
    }

    /// Executes the looped Inkling 2 schedule (`visits()`) on GPU and returns `[T, vocab_size]` FP32 logits.
    pub fn forward(
        &self,
        ctx: &CudaContext,
        stream: &CudaStream,
        state: &mut Inkling2State,
        tokens: &[i32],
    ) -> ModelResult<Vec<f32>> {
        self.forward_impl(ctx, stream, state, tokens, false, true)
    }

    /// Executes Inkling2 forward pass returning only the final token's `[vocab]` FP32 logits.
    pub fn forward_last(
        &self,
        ctx: &CudaContext,
        stream: &CudaStream,
        state: &mut Inkling2State,
        tokens: &[i32],
    ) -> ModelResult<Vec<f32>> {
        self.forward_impl(ctx, stream, state, tokens, true, true)
    }

    /// Executes Inkling2 forward pass updating KV state while skipping `output_head`.
    pub fn forward_skip_logits(
        &self,
        ctx: &CudaContext,
        stream: &CudaStream,
        state: &mut Inkling2State,
        tokens: &[i32],
    ) -> ModelResult<()> {
        let _ = self.forward_impl(ctx, stream, state, tokens, true, false)?;
        Ok(())
    }

    fn forward_impl(
        &self,
        ctx: &CudaContext,
        stream: &CudaStream,
        state: &mut Inkling2State,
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
        let cfg = &self.config.text;
        let t = tokens.len();
        let h = cfg.hidden_size as usize;

        let tok_dev = ex.upload_i32(tokens)?;
        let cur = ex.alloc_bf16(t * h)?;
        embed_gather_bf16(
            ex.cache,
            ctx,
            stream,
            self.weights.token_embedding.direct_ptr()?,
            tok_dev.as_device_ptr(),
            cur.as_device_ptr(),
            t,
            h,
            cfg.vocab_size as usize,
        )?;
        let pos1 = ex.upload_i32(
            &(state.past_len as i32..(state.past_len + t) as i32).collect::<Vec<_>>(),
        )?;

        // GPU block residual stack: `blocks_buf` has capacity [max_blocks, t * h] BF16 on device.
        let max_blocks = (cfg.visits() / cfg.residual_block + 3) as usize;
        let blocks_buf = ex.alloc_bf16(max_blocks * t * h)?;
        copy_d2d_async(
            stream,
            cur.as_device_ptr(),
            blocks_buf.as_device_ptr(),
            t * h * 2,
        )?;
        let mut n_blocks = 1usize;

        let prev_pass = ex.alloc_bf16(t * h)?;
        let (normed, attn_out, moe_out) = (
            ex.alloc_bf16(t * h)?,
            ex.alloc_bf16(t * h)?,
            ex.alloc_bf16(t * h)?,
        );
        let core_layers = cfg.loop_cfg.core_layers();

        for v in 0..cfg.visits() {
            let l = cfg.visit_layer(v) as usize;
            let pass = cfg.visit_pass(v);
            let lw = &self.weights.layers[l];

            let x_attn = ex.alloc_bf16(t * h)?;
            if let Some(q_mix) = &lw.attention_mix_query {
                run_block_mix(
                    ex,
                    &blocks_buf,
                    n_blocks,
                    &cur,
                    q_mix,
                    &x_attn,
                    t,
                    h,
                    cfg.rms_norm_eps,
                )?;
            } else {
                copy_d2d_async(
                    stream,
                    cur.as_device_ptr(),
                    x_attn.as_device_ptr(),
                    t * h * 2,
                )?;
            }
            ex.rmsnorm(
                &x_attn,
                lw.attention_norm.direct_ptr()?,
                &normed,
                t,
                h,
                cfg.rms_norm_eps,
                RmsEpilogue::Plain,
            )?;

            let (nh, nkv, hd) = (
                cfg.heads as usize,
                cfg.kv_heads as usize,
                cfg.head_dim as usize,
            );
            let (qw, kw) = (nh * hd, nkv * hd);
            let (q, k, gate, vv) = (
                ex.alloc_bf16(t * qw)?,
                ex.alloc_bf16(t * kw)?,
                ex.alloc_bf16(t * qw)?,
                ex.alloc_bf16(t * kw)?,
            );
            ex.project(&lw.attention.query, &normed, t, &q)?;
            ex.project(&lw.attention.key, &normed, t, &k)?;
            ex.project(&lw.attention.gate, &normed, t, &gate)?;
            ex.project(&lw.attention.value, &normed, t, &vv)?;
            ex.apply_rope(
                &pos1,
                None,
                &q,
                &k,
                t,
                nh,
                nkv,
                hd,
                hd,
                10_000.0,
                [hd as u32 / 2, 0, 0],
            )?;

            let win = if lw.kind == AttentionKind::Sliding {
                cfg.sliding_window as usize
            } else {
                0
            };
            let sink_ptr = lw
                .attention
                .sink
                .as_ref()
                .map(|s| s.direct_ptr())
                .transpose()?;
            let raw_attn = ex.alloc_bf16(t * qw)?;
            state.kv_layers[v as usize].append_and_attend(
                ex.cache,
                ctx,
                stream,
                q.as_device_ptr(),
                k.as_device_ptr(),
                vv.as_device_ptr(),
                raw_attn.as_device_ptr(),
                state.past_len,
                t,
                nh,
                1.0 / (hd as f32).sqrt(),
                win,
                sink_ptr,
            )?;
            ex.sigmoid_mul(&raw_attn, &gate, &raw_attn, t * qw)?;
            ex.project(&lw.attention.output, &raw_attn, t, &attn_out)?;
            ex.residual_add(&cur, &attn_out, &cur, t * h)?;

            let x_mlp = ex.alloc_bf16(t * h)?;
            run_block_mix(
                ex,
                &blocks_buf,
                n_blocks,
                &cur,
                &lw.mlp_mix_query,
                &x_mlp,
                t,
                h,
                cfg.rms_norm_eps,
            )?;
            let mlp_in = if pass >= 1
                && let Some(msg) = &lw.mlp_gate_msg
            {
                let blended = ex.alloc_bf16(t * h)?;
                apply_message_gate(
                    ex,
                    msg,
                    &x_mlp,
                    &prev_pass,
                    &blended,
                    t,
                    h,
                    cfg.loop_cfg.message_rank as usize,
                    cfg.rms_norm_eps,
                )?;
                blended
            } else {
                x_mlp
            };
            ex.rmsnorm(
                &mlp_in,
                lw.mlp_norm.direct_ptr()?,
                &normed,
                t,
                h,
                cfg.rms_norm_eps,
                RmsEpilogue::Plain,
            )?;
            let bias_ptr = lw
                .router_bias
                .as_ref()
                .map(|b| b.direct_ptr())
                .transpose()?;
            let moe_opts = MoeDispatchOptions {
                num_experts: cfg.experts as usize,
                top_k: cfg.top_k as usize,
                hidden_size: h,
                intermediate_size: cfg.intermediate as usize,
                use_sigmoid: true,
                renorm: true,
                route_scale: cfg.route_scale,
                gate_softcap: cfg.gate_softcap,
                up_softcap: cfg.up_softcap,
            };
            run_sparse_moe(
                ex.cache,
                ctx,
                stream,
                normed.as_device_ptr(),
                &lw.router,
                bias_ptr,
                &lw.experts,
                None,
                moe_opts,
                t,
                moe_out.as_device_ptr(),
            )?;
            ex.residual_add(&cur, &moe_out, &cur, t * h)?;

            if ((v + 1) % cfg.residual_block == 0) && (v + 1 < cfg.visits()) {
                let dst = blocks_buf.as_device_ptr() + ((n_blocks * t * h * 2) as u64);
                copy_d2d_async(stream, cur.as_device_ptr(), dst, t * h * 2)?;
                n_blocks += 1;
            }
            if cfg.in_core(l as u32) && (l as u32 + 1 == cfg.loop_cfg.core_end || core_layers == 1)
            {
                copy_d2d_async(
                    stream,
                    cur.as_device_ptr(),
                    prev_pass.as_device_ptr(),
                    t * h * 2,
                )?;
            }
        }

        if !emit_logits {
            state.past_len += t;
            return Ok(Vec::new());
        }
        let rows = if last_only { 1 } else { t };
        let cur_ptr = if last_only && t > 1 {
            cur.as_device_ptr() + ((t - 1) * h * 2) as u64
        } else {
            cur.as_device_ptr()
        };
        rmsnorm_bf16(
            ex.cache,
            ctx,
            stream,
            cur_ptr,
            self.weights.final_norm.direct_ptr()?,
            None,
            normed.as_device_ptr(),
            rows,
            h,
            cfg.rms_norm_eps,
            RmsEpilogue::Plain,
        )?;
        let voc = cfg.vocab_size as usize;
        let logits = ex.alloc_f32(rows * voc)?;
        ex.project_f32(&self.weights.output_head, &normed, rows, &logits)?;
        tanh_softcap_f32(
            ex.cache,
            ctx,
            stream,
            logits.as_device_ptr(),
            logits.as_device_ptr(),
            rows * voc,
            cfg.final_logit_softcap,
        )?;
        state.past_len += t;
        ex.download_f32(&logits, rows * voc)
    }
}

fn copy_d2d_async(stream: &CudaStream, src: u64, dst: u64, bytes: usize) -> ModelResult<()> {
    let drv = CudaDriver::global()?;
    let rc = unsafe { (drv.cu_memcpy_d_to_d_async)(dst, src, bytes, stream.raw()) };
    Ok(drv.check(rc, "cuMemcpyDtoDAsync_v2")?)
}

#[allow(clippy::too_many_arguments)]
fn run_block_mix(
    ex: GpuExec<'_>,
    blocks_buf: &DeviceBuffer,
    n_blocks: usize,
    cur: &DeviceBuffer,
    query: &DeviceWeight,
    out: &DeviceBuffer,
    t: usize,
    h: usize,
    eps: f32,
) -> ModelResult<()> {
    let cur_slot = blocks_buf.as_device_ptr() + ((n_blocks * t * h * 2) as u64);
    copy_d2d_async(ex.stream, cur.as_device_ptr(), cur_slot, t * h * 2)?;
    Ok(block_residual_mix_bf16(
        ex.cache,
        ex.ctx,
        ex.stream,
        blocks_buf.as_device_ptr(),
        query.direct_ptr()?,
        out.as_device_ptr(),
        t,
        n_blocks + 1,
        h,
        eps,
    )?)
}
