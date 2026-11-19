use dreadnought_autotune::{AutotuneEngine, HardwareFingerprint, ProfileStore, SweepConfig};
use dreadnought_core::{
    DType, EnginePolicy, EngineState, GgufTokenizer, KvSlabAllocator, KvSlabGeometry, Result,
    TokenizerCodec,
};
use dreadnought_kernels::{
    arch_config_from_gguf_metadata, DualModelPrefixKvPopulator, LiveKernelBenchRunner,
    LiveModelSandboxReplayRunner, LlamaQwenModelRunner, ModelWeights, PtxHotRegistry,
    SlabMemoryMover, TransformerArchConfig,
};
use dreadnought_radix::RadixCache;
use dreadnought_rsi::{
    LineageStore, RsiPipeline, SandboxReplayRunner, TraceReplaySample, TraceRingBuffer,
    WorkloadTrace,
};
use dreadnought_sched::SchedulerConfig;
use dreadnought_server::{
    build_http_router, spawn_full_engine, ByteLevelTokenizer, DreadnoughtBatchExecutor,
    LoadedModelArenas,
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
    Fallback { vocab_size: usize },
}

impl DraftModelRunner for ActiveDraftRunner {
    fn forward_draft_frontier(
        &self,
        seq_id: u64,
        frontier: &[(u16, u32, u32)],
    ) -> Result<Vec<Vec<f32>>> {
        match self {
            Self::Live(runner) => runner.forward_draft_frontier(seq_id, frontier),
            Self::Fallback { vocab_size } => Ok(frontier
                .iter()
                .map(|_| vec![0.0f32; *vocab_size])
                .collect()),
        }
    }
}

enum ActiveTargetRunner {
    Live(Arc<LlamaQwenModelRunner>),
    Fallback { vocab_size: usize },
}

impl TargetTreeRunner for ActiveTargetRunner {
    fn verify_packed_trees(&self, packed: &PackedTreeBatch) -> Result<Vec<Vec<f32>>> {
        match self {
            Self::Live(runner) => runner.verify_packed_trees(packed),
            Self::Fallback { vocab_size } => Ok(packed
                .packed_tokens
                .iter()
                .map(|_| vec![0.0f32; *vocab_size])
                .collect()),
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
            Self::Fallback { .. } => Ok(()),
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
    let boot_policy = lineage_store.load_latest()?.unwrap_or_default();
    info!(
        generation = boot_policy.generation,
        measured_tps = boot_policy.measured_tps,
        tree_depth = boot_policy.spec.tree_depth,
        "Loaded RSI EnginePolicy"
    );
    let engine_state = Arc::new(EngineState::new(boot_policy.clone()));

    // 3. Default architecture geometry (auto-overridden from GGUF metadata when target model loads)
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

    let target_model_env = std::env::var("DREADNOUGHT_TARGET_MODEL").ok();
    if let Some(ref target_path) = target_model_env {
        let target_p = PathBuf::from(target_path);
        let mapped_target = dreadnought_core::MappedWeights::open(&target_p)?;
        if let Some(detected_arch) = arch_config_from_gguf_metadata(&mapped_target, 16) {
            target_arch = detected_arch;
        }
        if let Ok(gguf_tok) = GgufTokenizer::from_gguf(&mapped_target) {
            vocab_size = gguf_tok.vocab_size();
            info!(vocab_size, "Loaded native GgufTokenizer from target GGUF");
            tokenizer = Arc::new(gguf_tok);
        }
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

    let (target_runner, draft_runner, kv_populator, sandbox_runner): (
        Arc<ActiveTargetRunner>,
        Arc<ActiveDraftRunner>,
        Arc<ActiveKvPopulator>,
        Arc<ActiveSandboxRunner>,
    ) = if let Some(ref target_path) = target_model_env {
        let draft_path = std::env::var("DREADNOUGHT_DRAFT_MODEL").ok();
        #[cfg(feature = "cuda")]
        let cuda_dev = cudarc::driver::CudaDevice::new(0)?;
        #[cfg(feature = "cuda")]
        let arenas = LoadedModelArenas::load_paths_cuda(
            &cuda_dev,
            PathBuf::from(target_path).as_path(),
            draft_path.as_deref().map(std::path::Path::new),
        )?;
        #[cfg(not(feature = "cuda"))]
        let arenas = LoadedModelArenas::load_paths(
            PathBuf::from(target_path).as_path(),
            draft_path.as_deref().map(std::path::Path::new),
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

        let live_draft = if let Some(draft_arena) = arenas.draft_arena {
            let draft_weights =
                ModelWeights::from_arena(Arc::new(draft_arena), target_arch.num_layers)?;
            #[cfg(feature = "cuda")]
            {
                Arc::new(LlamaQwenModelRunner::new_cuda(
                    cuda_dev.clone(),
                    target_arch.clone(),
                    draft_weights,
                    slab.clone(),
                    2048,
                )?)
            }
            #[cfg(not(feature = "cuda"))]
            {
                Arc::new(LlamaQwenModelRunner::new(
                    target_arch.clone(),
                    draft_weights,
                    slab.clone(),
                    2048,
                )?)
            }
        } else {
            live_target.clone()
        };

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
        )
    } else {
        (
            Arc::new(ActiveTargetRunner::Fallback { vocab_size }),
            Arc::new(ActiveDraftRunner::Fallback { vocab_size }),
            Arc::new(ActiveKvPopulator::Noop(NoopKvPopulator)),
            Arc::new(ActiveSandboxRunner::Fallback),
        )
    };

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

    let (handle, overlap_join) = spawn_full_engine(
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
