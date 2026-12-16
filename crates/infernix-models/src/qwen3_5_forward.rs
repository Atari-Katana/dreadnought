//! GPU forward executor for Qwen3.5 Dense & MoE models (`MOD-01`).

use std::path::Path;

use infernix_artifact::reader::ArtifactReader;
use infernix_core::cuda::{CUdeviceptr, CudaContext, CudaStream};
use infernix_core::kv_format::KvCacheStorage;
use infernix_ops::KernelCache;

use crate::error::{ModelError, ModelResult};
use crate::forward_scratch::ForwardScratch;
use crate::gdn_layer::GdnLayerState;
use crate::gpu_exec::GpuExec;
use crate::kv_state::PagedKvLayer;
use crate::load_options::LoadOptions;
use crate::qwen3_5_config::{MixerKind, Qwen3_5Config};
use crate::qwen3_5_graph::{DecodeGraphState, can_use_decode_graph};
pub use crate::qwen3_5_weights::Qwen3_5State;
use crate::qwen3_5_weights::{
    Qwen3_5Weights, load_qwen3_5_bundle, load_qwen3_5_bundle_from_reader,
};
use crate::weight_placement::gather_embeddings_bf16_async;
use crate::weights_loader::ArtifactWeightStore;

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
        let (config, store, weights) = load_qwen3_5_bundle(ctx, path, opts)?;
        Ok(Self {
            config,
            store,
            weights,
            cache: KernelCache::new(),
        })
    }

    /// Uploads Qwen3.5 weights from an already-opened [`ArtifactReader`].
    pub fn load_from_reader(
        ctx: &CudaContext,
        reader: &ArtifactReader,
        opts: &LoadOptions,
    ) -> ModelResult<Self> {
        let (config, store, weights) = load_qwen3_5_bundle_from_reader(ctx, reader, opts)?;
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
            decode_graph: DecodeGraphState::default(),
            kv_layers,
            gdn_layers,
            scratch: ForwardScratch::new(ctx)?,
            past_len: 0,
            rope_pos_offset: 0,
            beacon_kv_len: 0,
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
        self.forward_host(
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
        self.forward_host(ctx, stream, state, tokens, positions_3d, apply_ablate, true)
    }

    /// Executes Qwen3.5 forward pass updating recurrent KV/GDN state while skipping `output_head`.
    pub fn forward_skip_logits(
        &self,
        ctx: &CudaContext,
        stream: &CudaStream,
        state: &mut Qwen3_5State,
        tokens: &[i32],
        positions_3d: Option<&[i32]>,
        apply_ablate: bool,
    ) -> ModelResult<()> {
        self.prepare_and_run_layers(
            ctx,
            stream,
            state,
            tokens,
            positions_3d,
            apply_ablate,
            0,
            None,
        )?;
        state.past_len += tokens.len();
        Ok(())
    }

    /// Executes Qwen3.5 forward pass and leaves the last token's `[vocab]` FP32 logits on GPU.
    pub fn forward_last_device(
        &self,
        ctx: &CudaContext,
        stream: &CudaStream,
        state: &mut Qwen3_5State,
        tokens: &[i32],
        positions_3d: Option<&[i32]>,
        apply_ablate: bool,
    ) -> ModelResult<(CUdeviceptr, usize)> {
        let v = self.config.text.vocab_size as usize;
        self.run_to_logits(ctx, stream, state, tokens, positions_3d, apply_ablate, true)?;
        Ok((state.scratch.logits_f32.as_device_ptr(), v))
    }

    /// Executes forward pass and samples one token on GPU (`8`-byte async D2H, skipping 1 MiB logits copy).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_sample_next(
        &self,
        ctx: &CudaContext,
        stream: &CudaStream,
        state: &mut Qwen3_5State,
        tokens: &[i32],
        apply_ablate: bool,
        temperature: f32,
        top_k: u32,
        top_p: f32,
        min_p: f32,
        seed: u64,
    ) -> ModelResult<(i32, f32)> {
        let v = self.config.text.vocab_size as usize;
        self.run_to_logits(ctx, stream, state, tokens, None, apply_ablate, true)?;
        let ex = GpuExec {
            cache: &self.cache,
            ctx,
            stream,
        };
        ex.sample_device_logits(
            &mut state.scratch,
            v,
            temperature,
            top_k,
            top_p,
            min_p,
            seed,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_host(
        &self,
        ctx: &CudaContext,
        stream: &CudaStream,
        state: &mut Qwen3_5State,
        tokens: &[i32],
        positions_3d: Option<&[i32]>,
        apply_ablate: bool,
        last_only: bool,
    ) -> ModelResult<Vec<f32>> {
        let logits_rows = if last_only { 1 } else { tokens.len() };
        let v = self.config.text.vocab_size as usize;
        self.run_to_logits(
            ctx,
            stream,
            state,
            tokens,
            positions_3d,
            apply_ablate,
            last_only,
        )?;
        let ex = GpuExec {
            cache: &self.cache,
            ctx,
            stream,
        };
        ex.download_f32(&state.scratch.logits_f32, logits_rows * v)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_to_logits(
        &self,
        ctx: &CudaContext,
        stream: &CudaStream,
        state: &mut Qwen3_5State,
        tokens: &[i32],
        positions_3d: Option<&[i32]>,
        apply_ablate: bool,
        last_only: bool,
    ) -> ModelResult<()> {
        if tokens.is_empty() {
            return Err(ModelError::InvalidInput("empty token slice".into()));
        }
        let t = tokens.len();
        if t == 1
            && positions_3d.is_none()
            && !state.decode_graph.disabled
            && state.rope_pos_offset == 0
            && can_use_decode_graph(&self.config.text, &self.weights)
        {
            return self.run_t1_graphed_to_logits(ctx, stream, state, tokens[0], apply_ablate);
        }
        let logits_rows = if last_only { 1 } else { t };
        self.prepare_and_run_layers(
            ctx,
            stream,
            state,
            tokens,
            positions_3d,
            apply_ablate,
            logits_rows,
            None,
        )?;
        self.project_logits_only(ctx, stream, state, t, last_only)?;
        state.past_len += t;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_and_run_layers(
        &self,
        ctx: &CudaContext,
        stream: &CudaStream,
        state: &mut Qwen3_5State,
        tokens: &[i32],
        positions_3d: Option<&[i32]>,
        apply_ablate: bool,
        logits_rows: usize,
        pos_dev_splits: Option<(CUdeviceptr, usize)>,
    ) -> ModelResult<()> {
        if tokens.is_empty() {
            return Err(ModelError::InvalidInput("empty token slice".into()));
        }
        let t = tokens.len();
        let cfg = &self.config.text;
        let (h, v) = (cfg.hidden_size as usize, cfg.vocab_size as usize);
        let log_pos = state.logical_pos();
        let sc = &mut state.scratch;
        sc.ensure_forward_with_logits(ctx, stream, t, logits_rows, h, v)?;
        gather_embeddings_bf16_async(
            &self.cache,
            ctx,
            stream,
            &self.weights.token_embedding,
            tokens,
            &mut sc.tok_i32,
            &mut sc.pinned_tok,
            &mut sc.pinned_embed,
            &mut sc.hidden_bf16,
            h,
            v,
        )?;
        if t == 1 {
            ForwardScratch::upload_i32_async(
                &mut sc.pos1_i32,
                &mut sc.pinned_pos1,
                ctx,
                stream,
                &[log_pos as i32],
            )?;
        } else {
            let pos_vec: Vec<i32> = (log_pos as i32..(log_pos + t) as i32).collect();
            ForwardScratch::upload_i32_async(
                &mut sc.pos1_i32,
                &mut sc.pinned_pos1,
                ctx,
                stream,
                &pos_vec,
            )?;
        }
        let has_pos3 = match positions_3d {
            Some(p3) if p3.len() == 3 * t => {
                ForwardScratch::upload_i32_async(
                    &mut sc.pos3_i32,
                    &mut sc.pinned_pos3,
                    ctx,
                    stream,
                    p3,
                )?;
                true
            }
            Some(_) => {
                return Err(ModelError::InvalidInput(
                    "positions_3d length != 3 * tokens".into(),
                ));
            }
            None => false,
        };
        self.run_layers_body(
            ctx,
            stream,
            state,
            t,
            has_pos3,
            apply_ablate,
            pos_dev_splits,
        )
    }
}
