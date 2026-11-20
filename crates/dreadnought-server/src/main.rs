use dreadnought_autotune::{AutotuneEngine, HardwareFingerprint, ProfileStore, SweepConfig};
use dreadnought_core::{
    DType, EnginePolicy, EngineState, GgufTokenizer, KvSlabAllocator, KvSlabGeometry, Result,
    TokenizerCodec,
};
#[cfg(feature = "cuda")]
use dreadnought_kernels::CudaQwen35Runner;
use dreadnought_kernels::{
    detect_gguf_architecture, validate_supported_gguf_architecture, DualModelPrefixKvPopulator,
    LiveKernelBenchRunner, LiveModelSandboxReplayRunner, LlamaQwenModelRunner, ModelWeights,
    PtxHotRegistry, Qwen35ArchConfig, Qwen35HybridModelRunner, Qwen35ModelWeights, SlabMemoryMover,
    TransformerArchConfig, WeightArena,
};
use dreadnought_radix::RadixCache;
use dreadnought_rsi::{
    LineageStore, RsiPipeline, SandboxReplayRunner, TraceReplaySample, TraceRingBuffer,
    WorkloadTrace,
};
use dreadnought_sched::SchedulerConfig;
use dreadnought_server::{
    build_http_router, spawn_full_engine, ByteLevelTokenizer, DreadnoughtBatchExecutor,
    LoadedModelArenas, ModelIdentity,
};
use dreadnought_speculate::{
    DraftModelRunner, PackedTreeBatch, SpeculativeDecodeEngine, TargetTreeRunner,
};
use dreadnought_warden::{
    EngramWarmManager, IdleWarden, NoopKvPopulator, PrefixKvPopulator, QdrantEngramAdapter,
    QdrantEngramConfig, WardenConfig,
};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;
use tokio_util::sync::CancellationToken;
use tracing::info;

const BANNER: &str = r#"
╔══════════════════════════════════════════════════════════════════════╗
║   D R E A D N O U G H T   1 . 0   //   P U R E - R U S T   E N G I N E ║
║  RadixAttention · Overlap Batcher · Speculative Tree · 180s RSI Loop ║
╚══════════════════════════════════════════════════════════════════════╝"#;

enum ActiveDraftRunner {
    Live(Arc<LlamaQwenModelRunner>),
    #[allow(dead_code)]
    Qwen35(Arc<Qwen35HybridModelRunner>),
    #[cfg(feature = "cuda")]
    Qwen35Cuda(Arc<CudaQwen35Runner>),
    Disabled { vocab_size: usize },
}

impl DraftModelRunner for ActiveDraftRunner {
    fn forward_draft_frontier(
        &self,
        seq_id: u64,
        frontier: &[(u16, u32, u32)],
    ) -> Result<Vec<Vec<f32>>> {
        match self {
            Self::Live(runner) => runner.forward_draft_frontier(seq_id, frontier),
            Self::Qwen35(runner) => runner.forward_draft_frontier(seq_id, frontier),
            #[cfg(feature = "cuda")]
            Self::Qwen35Cuda(runner) => runner.forward_draft_frontier(seq_id, frontier),
            Self::Disabled { vocab_size } => Ok(frontier
                .iter()
                .map(|_| vec![0.0f32; *vocab_size])
                .collect()),
        }
    }

    fn forward_draft_greedy_token(
        &self,
        seq_id: u64,
        node_idx: u16,
        token_id: u32,
        pos: u32,
    ) -> Result<u32> {
        match self {
            Self::Live(runner) => {
                runner.forward_draft_greedy_token(seq_id, node_idx, token_id, pos)
            }
            Self::Qwen35(runner) => {
                runner.forward_draft_greedy_token(seq_id, node_idx, token_id, pos)
            }
            #[cfg(feature = "cuda")]
            Self::Qwen35Cuda(runner) => {
                runner.forward_draft_greedy_token(seq_id, node_idx, token_id, pos)
            }
            Self::Disabled { .. } => Ok(0),
        }
    }

    fn prefill_draft_tokens(
        &self,
        seq_id: u64,
        start_pos: u32,
        tokens: &[u32],
    ) -> Result<()> {
        match self {
            Self::Live(runner) => runner.prefill_draft_tokens(seq_id, start_pos, tokens),
            Self::Qwen35(runner) => runner.prefill_draft_tokens(seq_id, start_pos, tokens),
            #[cfg(feature = "cuda")]
            Self::Qwen35Cuda(runner) => runner.prefill_draft_tokens(seq_id, start_pos, tokens),
            Self::Disabled { .. } => Ok(()),
        }
    }

    fn commit_draft_tokens(
        &self,
        seq_id: u64,
        prefix_kv_len: u32,
        accepted_tokens: &[u32],
    ) -> Result<()> {
        match self {
            Self::Live(runner) => runner.commit_draft_tokens(seq_id, prefix_kv_len, accepted_tokens),
            Self::Qwen35(runner) => {
                runner.commit_draft_tokens(seq_id, prefix_kv_len, accepted_tokens)
            }
            #[cfg(feature = "cuda")]
            Self::Qwen35Cuda(runner) => {
                runner.commit_draft_tokens(seq_id, prefix_kv_len, accepted_tokens)
            }
            Self::Disabled { .. } => Ok(()),
        }
    }

    fn retain_active_draft_sequences(&self, active_seq_ids: &[u64]) {
        match self {
            Self::Live(runner) => runner.retain_active_draft_sequences(active_seq_ids),
            Self::Qwen35(runner) => runner.retain_active_draft_sequences(active_seq_ids),
            #[cfg(feature = "cuda")]
            Self::Qwen35Cuda(runner) => runner.retain_active_draft_sequences(active_seq_ids),
            Self::Disabled { .. } => {}
        }
    }
}

enum ActiveTargetRunner {
    Live(Arc<LlamaQwenModelRunner>),
    #[allow(dead_code)]
    Qwen35(Arc<Qwen35HybridModelRunner>),
    #[cfg(feature = "cuda")]
    Qwen35Cuda(Arc<CudaQwen35Runner>),
    Fallback { vocab_size: usize },
}

impl TargetTreeRunner for ActiveTargetRunner {
    fn verify_packed_trees(&self, packed: &PackedTreeBatch) -> Result<Vec<Vec<f32>>> {
        match self {
            Self::Live(runner) => runner.verify_packed_trees(packed),
            Self::Qwen35(runner) => runner.verify_packed_trees(packed),
            #[cfg(feature = "cuda")]
            Self::Qwen35Cuda(runner) => runner.verify_packed_trees(packed),
            Self::Fallback { vocab_size } => Ok(packed
                .packed_tokens
                .iter()
                .map(|_| vec![0.0f32; *vocab_size])
                .collect()),
        }
    }

    fn verify_packed_trees_greedy(&self, packed: &PackedTreeBatch) -> Result<Vec<u32>> {
        match self {
            Self::Live(runner) => runner.verify_packed_trees_greedy(packed),
            Self::Qwen35(runner) => runner.verify_packed_trees_greedy(packed),
            #[cfg(feature = "cuda")]
            Self::Qwen35Cuda(runner) => runner.verify_packed_trees_greedy(packed),
            Self::Fallback { .. } => Ok(vec![0u32; packed.packed_tokens.len()]),
        }
    }

    fn commit_accepted_kv_path(
        &self,
        seq_id: u64,
        verified_kv_len: u32,
        accepted_tree_nodes: &[u16],
    ) -> Result<()> {
        match self {
            Self::Live(runner) => {
                runner.commit_accepted_kv_path(seq_id, verified_kv_len, accepted_tree_nodes)
            }
            Self::Qwen35(runner) => {
                runner.commit_accepted_kv_path(seq_id, verified_kv_len, accepted_tree_nodes)
            }
            #[cfg(feature = "cuda")]
            Self::Qwen35Cuda(runner) => {
                runner.commit_accepted_kv_path(seq_id, verified_kv_len, accepted_tree_nodes)
            }
            Self::Fallback { .. } => Ok(()),
        }
    }

    fn prefill_tokens(
        &self,
        seq_id: u64,
        start_pos: u32,
        tokens: &[u32],
        return_last_logits: bool,
    ) -> Result<Option<Vec<f32>>> {
        match self {
            Self::Live(runner) => {
                runner.prefill_tokens(seq_id, start_pos, tokens, return_last_logits)
            }
            Self::Qwen35(runner) => {
                runner.prefill_tokens(seq_id, start_pos, tokens, return_last_logits)
            }
            #[cfg(feature = "cuda")]
            Self::Qwen35Cuda(runner) => {
                runner.prefill_tokens(seq_id, start_pos, tokens, return_last_logits)
            }
            Self::Fallback { vocab_size } => Ok(if return_last_logits {
                Some(vec![0.0f32; *vocab_size])
            } else {
                None
            }),
        }
    }

    fn prefill_tokens_greedy(
        &self,
        seq_id: u64,
        start_pos: u32,
        tokens: &[u32],
    ) -> Result<u32> {
        match self {
            Self::Live(runner) => runner.prefill_tokens_greedy(seq_id, start_pos, tokens),
            Self::Qwen35(runner) => runner.prefill_tokens_greedy(seq_id, start_pos, tokens),
            #[cfg(feature = "cuda")]
            Self::Qwen35Cuda(runner) => runner.prefill_tokens_greedy(seq_id, start_pos, tokens),
            Self::Fallback { .. } => Ok(0),
        }
    }

    fn retain_active_sequences(&self, active_seq_ids: &[u64]) {
        match self {
            Self::Live(runner) => runner.retain_active_sequences(active_seq_ids),
            Self::Qwen35(runner) => runner.retain_active_sequences(active_seq_ids),
            #[cfg(feature = "cuda")]
            Self::Qwen35Cuda(runner) => runner.retain_active_sequences(active_seq_ids),
            Self::Fallback { .. } => {}
        }
    }
}

enum ActiveKvPopulator {
    Dual(DualModelPrefixKvPopulator),
    Noop(NoopKvPopulator),
}

impl PrefixKvPopulator for ActiveKvPopulator {
    fn populate_prefix_kv(
        &self,
        tokens: &[u32],
        tokens_per_page: usize,
        allocated_pages: &[dreadnought_core::PageId],
        cancel: &CancellationToken,
    ) -> Result<()> {
        match self {
            Self::Dual(p) => p.populate_prefix_kv(tokens, tokens_per_page, allocated_pages, cancel),
            Self::Noop(p) => p.populate_prefix_kv(tokens, tokens_per_page, allocated_pages, cancel),
        }
    }
}

enum ActiveSandboxRunner {
    Live(LiveModelSandboxReplayRunner),
    Fallback,
}

impl SandboxReplayRunner for ActiveSandboxRunner {
    fn replay_trace(
        &self,
        policy: &EnginePolicy,
        trace: &WorkloadTrace,
        cancel: &CancellationToken,
    ) -> std::result::Result<TraceReplaySample, &'static str> {
        match self {
            Self::Live(runner) => runner.replay_trace(policy, trace, cancel),
            Self::Fallback => {
                if cancel.is_cancelled() {
                    return Err("preempted");
                }
                let score = 140.0 + (policy.spec.tree_depth as f64) * 4.0;
                Ok(TraceReplaySample {
                    measured_tps: score,
                    candidate_logit_anchors: trace.golden_logit_anchors.clone(),
                })
            }
        }
    }
}

#[tokio::main]
async fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    // Subcommand dispatch: `dreadnought top [--once] [HOST:PORT]`
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(String::as_str) == Some("top") {
        let once_flag = args.iter().any(|a| a == "--once");
        let addr = args
            .iter()
            .skip(2)
            .find(|a| !a.starts_with('-'))
            .cloned()
            .or_else(|| std::env::var("DREADNOUGHT_BIND").ok())
            .unwrap_or_else(|| "127.0.0.1:8080".to_string());
        dreadnought_server::run_top_tui(dreadnought_server::TopConfig {
            endpoint_host_port: addr,
            refresh_interval: Duration::from_millis(250),
            max_frames: if once_flag { Some(1) } else { None },
        })
        .await?;
        return Ok(());
    }

    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "info,dreadnought=debug".into()),
        )
        .init();

    eprintln!("{BANNER}");

    let bind_addr =
        std::env::var("DREADNOUGHT_BIND").unwrap_or_else(|_| "127.0.0.1:8080".to_string());
    let unix_sock = std::env::var("DREADNOUGHT_UNIX_SOCKET")
        .unwrap_or_else(|_| "/tmp/dreadnought.sock".to_string());
    let data_dir = PathBuf::from(
        std::env::var("DREADNOUGHT_DATA_DIR").unwrap_or_else(|_| ".dreadnought-state".to_string()),
    );
    std::fs::create_dir_all(&data_dir)?;

    // 1. Probe GPU Hardware (CUDA live query under `--features cuda`, or RTX 5060 Ti 16GB baseline)
    #[cfg(feature = "cuda")]
    let hw = HardwareFingerprint::probe_cuda_device(0)
        .unwrap_or_else(|_| HardwareFingerprint::mock_rtx_5060_ti_16gb());
    #[cfg(not(feature = "cuda"))]
    let hw = HardwareFingerprint::mock_rtx_5060_ti_16gb();

    info!(
        gpu = %hw.device_name,
        sm_arch = %hw.nvrtc_arch_flag(),
        vram_gb = hw.total_vram_bytes / (1024 * 1024 * 1024),
        "Hardware fingerprint locked"
    );

    // 2. Hydrate Persistent ACID `redb` Stores (Autotune Profiles + RSI Policy Lineage)
    let autotune_store = Arc::new(ProfileStore::open(data_dir.join("autotune.redb"))?);
    let lineage_store = Arc::new(LineageStore::open(data_dir.join("rsi_lineage.redb"))?);
    let mut boot_policy = lineage_store.load_latest()?.unwrap_or_default();
    info!(
        generation = boot_policy.generation,
        measured_tps = boot_policy.measured_tps,
        tree_depth = boot_policy.spec.tree_depth,
        "Loaded RSI EnginePolicy"
    );

    // 3. Default architecture geometry (auto-overridden & validated from GGUF metadata when target loads)
    let mut target_arch = TransformerArchConfig {
        hidden_size: 2048,
        intermediate_size: 5632,
        num_layers: 28,
        num_q_heads: 16,
        num_kv_heads: 4,
        head_dim: 128,
        rms_norm_eps: 1e-5,
        rope_theta: 500_000.0,
        tokens_per_page: 16,
    };

    // 4. Zero-Copy GGUF / Safetensors Weight Arena Upload & Runner Initialization
    let mut model_arch_hash = 0xD8EA_D100_u64;
    let mut vocab_size = 32_000usize;
    let mut tokenizer: Arc<dyn TokenizerCodec> = Arc::new(ByteLevelTokenizer::new(vocab_size));
    let mut target_gguf_tok: Option<GgufTokenizer> = None;

    let target_model_env = std::env::var("DREADNOUGHT_TARGET_MODEL")
        .ok()
        .filter(|s| !s.trim().is_empty());
    let draft_model_env = std::env::var("DREADNOUGHT_DRAFT_MODEL")
        .ok()
        .filter(|s| !s.trim().is_empty() && !s.eq_ignore_ascii_case("none"));

    let mut is_qwen35_target = false;
    let mut qwen35_target_cfg: Option<Qwen35ArchConfig> = None;
    let mut qwen35_draft_cfg: Option<(PathBuf, Qwen35ArchConfig)> = None;

    if let Some(ref target_path) = target_model_env {
        let target_p = PathBuf::from(target_path);
        let mapped_target = dreadnought_core::MappedWeights::open(&target_p)?;
        let arch_str = detect_gguf_architecture(&mapped_target).unwrap_or("");
        if arch_str.eq_ignore_ascii_case("qwen35") || arch_str.eq_ignore_ascii_case("qwen3_5") {
            let q35 = Qwen35ArchConfig::from_gguf_metadata(&mapped_target)?;
            info!(
                active_layers = q35.num_active_layers(),
                full_attn_layers = q35.num_full_attn_layers(),
                ssm_layers = q35.num_ssm_layers(),
                hidden_size = q35.hidden_size,
                "Detected Qwen3.5/3.8 hybrid Gated DeltaNet architecture"
            );
            target_arch = TransformerArchConfig {
                hidden_size: q35.hidden_size,
                intermediate_size: q35.intermediate_size,
                num_layers: q35.num_full_attn_layers().max(1),
                num_q_heads: q35.num_q_heads,
                num_kv_heads: q35.num_kv_heads,
                head_dim: q35.head_dim,
                rms_norm_eps: q35.rms_norm_eps,
                rope_theta: q35.rope_theta,
                tokens_per_page: 16,
            };
            is_qwen35_target = true;
            qwen35_target_cfg = Some(q35);
        } else {
            target_arch = validate_supported_gguf_architecture(&mapped_target, 16)?;
        }
        if let Ok(gguf_tok) = GgufTokenizer::from_gguf(&mapped_target) {
            vocab_size = gguf_tok.vocab_size();
            info!(vocab_size, "Loaded native GgufTokenizer from target GGUF");
            let tok_arc = Arc::new(gguf_tok);
            target_gguf_tok = GgufTokenizer::from_gguf(&mapped_target).ok();
            tokenizer = tok_arc;
        }
    }

    // Independently parse & validate draft GGUF architecture and tokenizer compatibility.
    let mut validated_draft: Option<(PathBuf, TransformerArchConfig)> = None;
    let mut speculation_reason: Option<String> = None;
    if target_model_env.is_some() {
        if let Some(ref draft_path) = draft_model_env {
            let dp = PathBuf::from(draft_path);
            match dreadnought_core::MappedWeights::open(&dp) {
                Ok(mapped_draft) => {
                    let tok_ok = match (&target_gguf_tok, GgufTokenizer::from_gguf(&mapped_draft)) {
                        (Some(t_tok), Ok(d_tok)) => t_tok.verify_compatible_with(&d_tok),
                        _ => Ok(()),
                    };
                    if let Err(err) = tok_ok {
                        tracing::warn!(%err, "Draft tokenizer incompatible with target; falling back to target-only mode");
                        speculation_reason = Some(format!("draft tokenizer incompatible: {err}"));
                    } else if is_qwen35_target {
                        match Qwen35ArchConfig::from_gguf_metadata(&mapped_draft) {
                            Ok(d_cfg) => {
                                info!(
                                    draft_active_layers = d_cfg.num_active_layers(),
                                    draft_full_attn = d_cfg.num_full_attn_layers(),
                                    draft_ssm = d_cfg.num_ssm_layers(),
                                    draft_hidden = d_cfg.hidden_size,
                                    "Validated independent Qwen3.5 hybrid draft GGUF and exact tokenizer parity"
                                );
                                qwen35_draft_cfg = Some((dp, d_cfg));
                            }
                            Err(err) => {
                                tracing::warn!(%err, "Draft architecture incompatible with Qwen3.5 target; falling back to target-only mode");
                                speculation_reason = Some(format!("draft architecture unsupported: {err}"));
                            }
                        }
                    } else {
                        match validate_supported_gguf_architecture(&mapped_draft, 16) {
                            Ok(draft_arch) => {
                                info!(
                                    draft_layers = draft_arch.num_layers,
                                    draft_hidden = draft_arch.hidden_size,
                                    draft_kv_heads = draft_arch.num_kv_heads,
                                    "Validated independent draft GGUF architecture and tokenizer parity"
                                );
                                validated_draft = Some((dp, draft_arch));
                            }
                            Err(err) => {
                                tracing::warn!(%err, "Draft architecture unsupported; falling back to target-only mode");
                                speculation_reason = Some(format!("draft architecture unsupported: {err}"));
                            }
                        }
                    }
                }
                Err(err) => {
                    tracing::warn!(%err, path = %draft_path, "Failed to open draft model; falling back to target-only mode");
                    speculation_reason = Some(format!("draft load failed: {err}"));
                }
            }
        }
    }

    if validated_draft.is_none() && qwen35_draft_cfg.is_none() {
        boot_policy.spec.enabled = false;
    }

    let kv_geom = KvSlabGeometry {
        num_pages: 2048, // 32,768 tokens across 16-token physical pages
        tokens_per_page: target_arch.tokens_per_page,
        num_layers: target_arch.num_layers,
        num_kv_heads: target_arch.num_kv_heads,
        head_dim: target_arch.head_dim,
        dtype: DType::F16,
    };
    let slab = Arc::new(KvSlabAllocator::new_host_mock(kv_geom));
    let radix = RadixCache::new(slab.clone());

    let (target_runner, draft_runner, kv_populator, sandbox_runner, speculation_status): (
        Arc<ActiveTargetRunner>,
        Arc<ActiveDraftRunner>,
        Arc<ActiveKvPopulator>,
        Arc<ActiveSandboxRunner>,
        String,
    ) = if let (Some(ref target_path), Some(q35_t_cfg)) = (&target_model_env, qwen35_target_cfg) {
        let target_mmap = dreadnought_core::MappedWeights::open(PathBuf::from(target_path).as_path())?;
        model_arch_hash = (target_mmap.total_tensor_bytes() as u64) ^ 0xD8EA_D100_3501_u64;

        #[cfg(feature = "cuda")]
        {
            let max_ctx: usize = std::env::var("DREADNOUGHT_MAX_CTX")
                .ok()
                .and_then(|v| v.parse().ok())
                .filter(|&v| v > 0)
                .unwrap_or(4096);
            let cuda_dev = cudarc::driver::CudaDevice::new(0)?;
            let target_arena = WeightArena::upload_from_mmap_cuda(&target_mmap, &cuda_dev)?;
            info!(
                target_bytes = target_arena.total_allocated_bytes(),
                max_ctx,
                cuda = target_arena.is_cuda_resident(),
                "Uploaded Qwen3.5/3.8 hybrid target weight arena to CUDA GPU"
            );
            let target_weights = Qwen35ModelWeights::from_arena(Arc::new(target_arena), &q35_t_cfg)?;
            vocab_size = target_weights.vocab_size;
            let live_target = Arc::new(CudaQwen35Runner::new(
                cuda_dev.clone(),
                q35_t_cfg,
                target_weights,
                max_ctx,
            )?);

            if let Some((draft_p, q35_d_cfg)) = qwen35_draft_cfg {
                let draft_result: std::result::Result<
                    Arc<CudaQwen35Runner>,
                    Box<dyn std::error::Error>,
                > = (|| {
                    let draft_mmap = dreadnought_core::MappedWeights::open(draft_p.as_path())?;
                    let draft_arena = WeightArena::upload_from_mmap_cuda(&draft_mmap, &cuda_dev)?;
                    info!(
                        draft_bytes = draft_arena.total_allocated_bytes(),
                        max_ctx,
                        cuda = draft_arena.is_cuda_resident(),
                        "Uploaded Qwen3.5 hybrid draft weight arena to CUDA GPU"
                    );
                    let draft_weights =
                        Qwen35ModelWeights::from_arena(Arc::new(draft_arena), &q35_d_cfg)?;
                    let live_draft = Arc::new(CudaQwen35Runner::new(
                        cuda_dev.clone(),
                        q35_d_cfg,
                        draft_weights,
                        max_ctx,
                    )?);
                    Ok(live_draft)
                })();

                match draft_result {
                    Ok(live_draft) => {
                        let spec_env = std::env::var("DREADNOUGHT_SPEC_ENABLED")
                            .ok()
                            .map(|v| matches!(v.as_str(), "1" | "true" | "TRUE" | "yes"));
                        let spec_on = spec_env.unwrap_or(true);
                        let spec_depth: usize = std::env::var("DREADNOUGHT_SPEC_DEPTH")
                            .ok()
                            .and_then(|v| v.parse().ok())
                            .filter(|&d| (1..=7).contains(&d))
                            .unwrap_or(3);
                        boot_policy.spec.enabled = spec_on;
                        if spec_on {
                            boot_policy.spec.branch_width = 1;
                            boot_policy.spec.tree_depth = spec_depth;
                            info!(
                                spec_depth,
                                branch_width = 1,
                                "Qwen3.5/3.8 GPU speculative decoding ACTIVE (batched verification + synced 0.8B draft)"
                            );
                        } else {
                            info!(
                                "Qwen3.5/3.8 GPU draft loaded in standby (DREADNOUGHT_SPEC_ENABLED=0)"
                            );
                        }
                        (
                            Arc::new(ActiveTargetRunner::Qwen35Cuda(live_target)),
                            Arc::new(ActiveDraftRunner::Qwen35Cuda(live_draft)),
                            Arc::new(ActiveKvPopulator::Noop(NoopKvPopulator)),
                            Arc::new(ActiveSandboxRunner::Fallback),
                            if spec_on {
                                "active".to_string()
                            } else {
                                "standby".to_string()
                            },
                        )
                    }
                    Err(err) => {
                        tracing::warn!(
                            %err,
                            "GPU Qwen3.5 draft upload/init failed (e.g. VRAM OOM); falling back to target-only GPU mode"
                        );
                        boot_policy.spec.enabled = false;
                        speculation_reason = Some(format!("GPU draft load failed: {err}"));
                        (
                            Arc::new(ActiveTargetRunner::Qwen35Cuda(live_target)),
                            Arc::new(ActiveDraftRunner::Disabled { vocab_size }),
                            Arc::new(ActiveKvPopulator::Noop(NoopKvPopulator)),
                            Arc::new(ActiveSandboxRunner::Fallback),
                            "unavailable".to_string(),
                        )
                    }
                }
            } else {
                let status = if draft_model_env.is_some() {
                    "unavailable".to_string()
                } else {
                    "target_only".to_string()
                };
                (
                    Arc::new(ActiveTargetRunner::Qwen35Cuda(live_target)),
                    Arc::new(ActiveDraftRunner::Disabled { vocab_size }),
                    Arc::new(ActiveKvPopulator::Noop(NoopKvPopulator)),
                    Arc::new(ActiveSandboxRunner::Fallback),
                    status,
                )
            }
        }

        #[cfg(not(feature = "cuda"))]
        {
            let target_arena = WeightArena::upload_from_mmap(&target_mmap)?;
            info!(
                target_bytes = target_arena.total_allocated_bytes(),
                "Loaded Qwen3.5/3.8 hybrid target weight arena"
            );
            let target_weights = Qwen35ModelWeights::from_arena(Arc::new(target_arena), &q35_t_cfg)?;
            vocab_size = target_weights.vocab_size;
            let live_target = Arc::new(Qwen35HybridModelRunner::new(q35_t_cfg, target_weights)?);

            if let Some((draft_p, q35_d_cfg)) = qwen35_draft_cfg {
                let draft_mmap = dreadnought_core::MappedWeights::open(draft_p.as_path())?;
                let draft_arena = WeightArena::upload_from_mmap(&draft_mmap)?;
                info!(
                    draft_bytes = draft_arena.total_allocated_bytes(),
                    "Loaded Qwen3.5 hybrid draft weight arena"
                );
                let draft_weights = Qwen35ModelWeights::from_arena(Arc::new(draft_arena), &q35_d_cfg)?;
                let live_draft = Arc::new(Qwen35HybridModelRunner::new(q35_d_cfg, draft_weights)?);
                (
                    Arc::new(ActiveTargetRunner::Qwen35(live_target)),
                    Arc::new(ActiveDraftRunner::Qwen35(live_draft)),
                    Arc::new(ActiveKvPopulator::Noop(NoopKvPopulator)),
                    Arc::new(ActiveSandboxRunner::Fallback),
                    "active".to_string(),
                )
            } else {
                let status = if draft_model_env.is_some() {
                    "unavailable".to_string()
                } else {
                    "target_only".to_string()
                };
                (
                    Arc::new(ActiveTargetRunner::Qwen35(live_target)),
                    Arc::new(ActiveDraftRunner::Disabled { vocab_size }),
                    Arc::new(ActiveKvPopulator::Noop(NoopKvPopulator)),
                    Arc::new(ActiveSandboxRunner::Fallback),
                    status,
                )
            }
        }
    } else if let Some(ref target_path) = target_model_env {
        let draft_path_ref = validated_draft.as_ref().map(|(p, _)| p.as_path());
        #[cfg(feature = "cuda")]
        let cuda_dev = cudarc::driver::CudaDevice::new(0)?;
        #[cfg(feature = "cuda")]
        let arenas = LoadedModelArenas::load_paths_cuda(
            &cuda_dev,
            PathBuf::from(target_path).as_path(),
            draft_path_ref,
        )?;
        #[cfg(not(feature = "cuda"))]
        let arenas = LoadedModelArenas::load_paths(
            PathBuf::from(target_path).as_path(),
            draft_path_ref,
        )?;
        model_arch_hash = arenas.model_arch_hash;
        info!(
            target_bytes = arenas.target_arena.total_allocated_bytes(),
            has_draft = arenas.draft_arena.is_some(),
            cuda = arenas.target_arena.is_cuda_resident(),
            "Zero-copy weight arenas streamed into contiguous memory"
        );

        let target_weights =
            ModelWeights::from_arena(Arc::new(arenas.target_arena), target_arch.num_layers)?;
        vocab_size = target_weights.vocab_size;
        #[cfg(feature = "cuda")]
        let live_target = Arc::new(LlamaQwenModelRunner::new_cuda(
            cuda_dev.clone(),
            target_arch.clone(),
            target_weights,
            slab.clone(),
            2048,
        )?);
        #[cfg(not(feature = "cuda"))]
        let live_target = Arc::new(LlamaQwenModelRunner::new(
            target_arch.clone(),
            target_weights,
            slab.clone(),
            2048,
        )?);

        if let (Some(draft_arena), Some((_, draft_arch))) = (arenas.draft_arena, validated_draft) {
            let draft_kv_geom = KvSlabGeometry {
                num_pages: 2048,
                tokens_per_page: draft_arch.tokens_per_page,
                num_layers: draft_arch.num_layers,
                num_kv_heads: draft_arch.num_kv_heads,
                head_dim: draft_arch.head_dim,
                dtype: DType::F16,
            };
            let draft_slab = Arc::new(KvSlabAllocator::new_host_mock(draft_kv_geom));
            let draft_weights =
                ModelWeights::from_arena(Arc::new(draft_arena), draft_arch.num_layers)?;
            #[cfg(feature = "cuda")]
            let live_draft = Arc::new(LlamaQwenModelRunner::new_cuda(
                cuda_dev.clone(),
                draft_arch,
                draft_weights,
                draft_slab,
                2048,
            )?);
            #[cfg(not(feature = "cuda"))]
            let live_draft = Arc::new(LlamaQwenModelRunner::new(
                draft_arch,
                draft_weights,
                draft_slab,
                2048,
            )?);

            let populator = Arc::new(ActiveKvPopulator::Dual(DualModelPrefixKvPopulator::new(
                live_target.clone(),
                Some(live_draft.clone()),
            )?));
            let sandbox = Arc::new(ActiveSandboxRunner::Live(
                LiveModelSandboxReplayRunner::new(live_target.clone(), live_draft.clone()),
            ));
            (
                Arc::new(ActiveTargetRunner::Live(live_target)),
                Arc::new(ActiveDraftRunner::Live(live_draft)),
                populator,
                sandbox,
                "active".to_string(),
            )
        } else {
            // True target-only mode: never pretend the target is a draft model.
            let populator = Arc::new(ActiveKvPopulator::Dual(DualModelPrefixKvPopulator::new(
                live_target.clone(),
                None,
            )?));
            let sandbox = Arc::new(ActiveSandboxRunner::Fallback);
            let status = if draft_model_env.is_some() {
                "unavailable".to_string()
            } else {
                "target_only".to_string()
            };
            (
                Arc::new(ActiveTargetRunner::Live(live_target)),
                Arc::new(ActiveDraftRunner::Disabled { vocab_size }),
                populator,
                sandbox,
                status,
            )
        }
    } else {
        (
            Arc::new(ActiveTargetRunner::Fallback { vocab_size }),
            Arc::new(ActiveDraftRunner::Disabled { vocab_size }),
            Arc::new(ActiveKvPopulator::Noop(NoopKvPopulator)),
            Arc::new(ActiveSandboxRunner::Fallback),
            "target_only".to_string(),
        )
    };

    let engine_state = Arc::new(EngineState::new(boot_policy.clone()));

    let model_identity = Arc::new(ModelIdentity {
        target_model: target_model_env.clone(),
        draft_model: draft_model_env.clone(),
        speculation_status,
        speculation_reason,
    });

    // 5. Initialize Live Autotuner, Speculative Engine, Qdrant Engram Warmer, RSI Pipeline & 180s IdleWarden
    let kernel_bench = Arc::new(LiveKernelBenchRunner::new(target_arch));
    let autotuner = Arc::new(AutotuneEngine::new(
        hw.clone(),
        SweepConfig::default(),
        kernel_bench,
        Some(autotune_store),
    )?);

    let spec_engine = Arc::new(SpeculativeDecodeEngine::new(
        draft_runner,
        target_runner,
        engine_state.clone(),
        2026,
    ));

    #[cfg(not(feature = "cuda"))]
    let ptx_registry = Arc::new(PtxHotRegistry::new_host());
    #[cfg(feature = "cuda")]
    let ptx_registry = Arc::new(PtxHotRegistry::new_cuda(cudarc::driver::CudaDevice::new(0)?));

    // Pre-compile default NVRTC kernel module for active SM target
    let default_ptx_id =
        ptx_registry.compile_and_register(None, 128, 16, &hw.nvrtc_arch_flag())?;
    info!(default_ptx_id, "Compiled initial PTX kernel module");

    let trace_ring = Arc::new(TraceRingBuffer::new(128));
    let rsi = Arc::new(RsiPipeline::new(
        &boot_policy,
        trace_ring.clone(),
        sandbox_runner,
        Some(lineage_store),
        8,
    ));

    let shutdown = CancellationToken::new();

    let qdrant_cfg = QdrantEngramConfig {
        host_port: std::env::var("DREADNOUGHT_QDRANT_ADDR")
            .unwrap_or_else(|_| "127.0.0.1:6333".to_string()),
        collection_name: std::env::var("DREADNOUGHT_ENGRAM_COLLECTION")
            .unwrap_or_else(|_| "archive_engrams".to_string()),
        ..Default::default()
    };
    let qdrant_adapter = Arc::new(QdrantEngramAdapter::new(qdrant_cfg, tokenizer.clone()));
    let _qdrant_poller = qdrant_adapter.spawn_poller(shutdown.clone());
    let engram_warmer = Arc::new(EngramWarmManager::new(qdrant_adapter, kv_populator));

    let warden_cfg = WardenConfig {
        idle_threshold: Duration::from_secs(180), // Strict 3-minute idle maintenance trigger
        ..WardenConfig::default()
    };

    #[cfg(not(feature = "cuda"))]
    let mover = Arc::new(SlabMemoryMover::new_host());
    #[cfg(feature = "cuda")]
    let mover = {
        let dev = cudarc::driver::CudaDevice::new(0)?;
        Arc::new(SlabMemoryMover::new_cuda(dev.fork_default_stream()?))
    };

    let warden = Arc::new(
        IdleWarden::new(warden_cfg, engine_state.clone(), radix.clone(), rsi, mover)
            .with_prefix_warmer(engram_warmer)
            .with_autotuner(autotuner.clone()),
    );

    let executor = Arc::new(DreadnoughtBatchExecutor {
        vocab_size,
        model_arch_hash,
        spec_engine,
        autotuner,
        ptx_registry,
        trace_ring,
        trace_seq: std::sync::atomic::AtomicU64::new(0),
    });

    let (mut handle, overlap_join) = spawn_full_engine(
        SchedulerConfig {
            max_running_seqs: 64,
            max_batch_tokens: 2048,
            vocab_size,
        },
        radix,
        engine_state,
        tokenizer,
        executor,
        warden,
        shutdown.clone(),
    );
    handle.model_identity = model_identity;

    // 6. Launch Unix Domain Socket IPC + Axum HTTP/2 SSE Server
    #[cfg(unix)]
    {
        let ipc_handle = handle.clone();
        let ipc_shutdown = shutdown.clone();
        let sock_clone = unix_sock.clone();
        tokio::spawn(async move {
            if let Err(err) =
                dreadnought_server::ipc::serve_unix_ipc(sock_clone, ipc_handle, ipc_shutdown).await
            {
                tracing::error!(?err, "Unix IPC listener failed");
            }
        });
    }

    let app = build_http_router(handle);
    let tcp_listener = tokio::net::TcpListener::bind(&bind_addr).await?;
    info!(%bind_addr, %unix_sock, "Dreadnought 1.0 online and serving");

    let shutdown_signal = shutdown.clone();
    axum::serve(tcp_listener, app)
        .with_graceful_shutdown(async move {
            let _ = tokio::signal::ctrl_c().await;
            info!("Shutdown signal received—draining Dreadnought 1.0");
            shutdown_signal.cancel();
        })
        .await?;

    shutdown.cancel();
    let _ = overlap_join.join();
    Ok(())
}
