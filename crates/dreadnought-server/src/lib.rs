pub mod engine_bridge;
pub mod http;
pub mod ipc;
pub mod protocol;
pub mod schema_cache;
pub mod top;

pub use engine_bridge::{
    spawn_full_engine, DreadnoughtBatchExecutor, LoadedModelArenas, ModelIdentity, ServerHandle,
};
pub use http::build_http_router;
pub use protocol::{ByteLevelTokenizer, TelemetrySnapshot, TokenizerCodec};
pub use schema_cache::SchemaFsmCache;
pub use top::{fetch_telemetry_http, run_top_tui, TopConfig, TopDashboardState};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::{SglangGenerateChunk, SglangGenerateRequest};
    use dreadnought_autotune::{
        AutotuneEngine, HardwareFingerprint, KernelBenchRunner, KernelTileConfig, SweepConfig,
        TuningKey,
    };
    use dreadnought_core::{DType, EnginePolicy, EngineState, KvSlabAllocator, KvSlabGeometry, Result};
    use dreadnought_kernels::{PtxHotRegistry, SlabMemoryMover};
    use dreadnought_radix::RadixCache;
    use dreadnought_rsi::{
        RsiPipeline, SandboxReplayRunner, TraceReplaySample, TraceRingBuffer, WorkloadTrace,
    };
    use dreadnought_sched::SchedulerConfig;
    use dreadnought_speculate::{
        DraftModelRunner, PackedTreeBatch, SpeculativeDecodeEngine, TargetTreeRunner,
    };
    use dreadnought_warden::{IdleWarden, WardenConfig};
    use std::sync::Arc;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio_util::sync::CancellationToken;

    struct SyntheticDrafter;
    impl DraftModelRunner for SyntheticDrafter {
        fn forward_draft_frontier(
            &self,
            _seq_id: u64,
            frontier: &[(u16, u32, u32)],
        ) -> Result<Vec<Vec<f32>>> {
            Ok(frontier
                .iter()
                .map(|_| {
                    let mut l = vec![-5.0f32; 256];
                    l[b'K' as usize] = 6.0;
                    l[b'1' as usize] = 4.0;
                    l[b',' as usize] = 4.5;
                    l[b'}' as usize] = 4.5;
                    l
                })
                .collect())
        }
    }

    struct SyntheticTarget;
    impl TargetTreeRunner for SyntheticTarget {
        fn verify_packed_trees(&self, packed: &PackedTreeBatch) -> Result<Vec<Vec<f32>>> {
            Ok(packed
                .packed_tokens
                .iter()
                .map(|_| {
                    let mut l = vec![-5.0f32; 256];
                    l[b'K' as usize] = 9.0;
                    l[b'1' as usize] = 4.0;
                    l[b',' as usize] = 4.5;
                    l[b'}' as usize] = 4.5;
                    l
                })
                .collect())
        }
        fn commit_accepted_kv_path(&self, _: u64, _: u32, _: &[u16]) -> Result<()> {
            Ok(())
        }
    }

    struct SyntheticBench;
    impl KernelBenchRunner for SyntheticBench {
        fn benchmark_tile(
            &self,
            _: &TuningKey,
            _: &KernelTileConfig,
            _: usize,
            _: usize,
            _: &CancellationToken,
        ) -> std::result::Result<(f64, f64), &'static str> {
            Ok((15.0, 500.0))
        }
    }

    struct SyntheticReplay;
    impl SandboxReplayRunner for SyntheticReplay {
        fn replay_trace(
            &self,
            policy: &EnginePolicy,
            trace: &WorkloadTrace,
            _: &CancellationToken,
        ) -> std::result::Result<TraceReplaySample, &'static str> {
            Ok(TraceReplaySample {
                measured_tps: 150.0 + (policy.spec.tree_depth as f64) * 5.0,
                candidate_logit_anchors: trace.golden_logit_anchors.clone(),
            })
        }
    }

    fn boot_test_stack(shutdown: CancellationToken) -> (ServerHandle, std::thread::JoinHandle<()>) {
        let geom = KvSlabGeometry {
            num_pages: 128,
            tokens_per_page: 4,
            num_layers: 2,
            num_kv_heads: 2,
            head_dim: 32,
            dtype: DType::F16,
        };
        let radix = RadixCache::new(Arc::new(KvSlabAllocator::new_host_mock(geom)));
        let policy = EnginePolicy::default();
        let state = Arc::new(EngineState::new(policy.clone()));
        let spec_engine = Arc::new(SpeculativeDecodeEngine::new(
            Arc::new(SyntheticDrafter),
            Arc::new(SyntheticTarget),
            state.clone(),
            7,
        ));
        let hw = HardwareFingerprint::mock_rtx_5060_ti_16gb();
        let autotuner = Arc::new(
            AutotuneEngine::new(hw, SweepConfig::default(), Arc::new(SyntheticBench), None)
                .unwrap(),
        );
        let trace_ring = Arc::new(TraceRingBuffer::new(32));
        let executor = Arc::new(DreadnoughtBatchExecutor {
            vocab_size: 256,
            model_arch_hash: 0x100,
            spec_engine,
            autotuner: autotuner.clone(),
            ptx_registry: Arc::new(PtxHotRegistry::new_host()),
            trace_ring: trace_ring.clone(),
            trace_seq: std::sync::atomic::AtomicU64::new(0),
        });
        let rsi = Arc::new(RsiPipeline::new(
            &policy,
            trace_ring,
            Arc::new(SyntheticReplay),
            None,
            2,
        ));
        let warden = Arc::new(
            IdleWarden::new(
                WardenConfig::default(),
                state.clone(),
                radix.clone(),
                rsi,
                Arc::new(SlabMemoryMover::new_host()),
            )
            .with_autotuner(autotuner),
        );
        let sched_cfg = SchedulerConfig {
            max_running_seqs: 16,
            max_batch_tokens: 256,
            vocab_size: 256,
        };
        spawn_full_engine(
            sched_cfg,
            radix,
            state,
            Arc::new(ByteLevelTokenizer::new(256)),
            executor,
            warden,
            shutdown,
        )
    }

    #[cfg(unix)]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn test_full_stack_unix_socket_ipc_and_telemetry() {
        let shutdown = CancellationToken::new();
        let (handle, overlap_join) = boot_test_stack(shutdown.clone());
        let sock_path = std::env::temp_dir().join(format!(
            "dreadnought_ipc_test_{}.sock",
            std::process::id()
        ));
        let sock_bg = sock_path.clone();
        let handle_bg = handle.clone();
        let shutdown_bg = shutdown.clone();
        tokio::spawn(async move {
            let _ = ipc::serve_unix_ipc(sock_bg, handle_bg, shutdown_bg).await;
        });

        for _ in 0..20 {
            if sock_path.exists() {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }

        let mut client = tokio::net::UnixStream::connect(&sock_path).await.unwrap();
        let req = SglangGenerateRequest {
            text: Some("Hello Dreadnought".into()),
            input_ids: None,
            max_new_tokens: 4,
            temperature: 0.0,
            stop_token_ids: vec![],
            stream: true,
            json_schema: None,
        };
        let payload = serde_json::to_vec(&req).unwrap();
        client
            .write_all(&(payload.len() as u32).to_le_bytes())
            .await
            .unwrap();
        client.write_all(&payload).await.unwrap();

        let mut received_tokens = Vec::new();
        loop {
            let mut len_buf = [0u8; 4];
            client.read_exact(&mut len_buf).await.unwrap();
            let frame_len = u32::from_le_bytes(len_buf) as usize;
            if frame_len == 0 {
                break;
            }
            let mut body = vec![0u8; frame_len];
            client.read_exact(&mut body).await.unwrap();
            let chunk: SglangGenerateChunk = serde_json::from_slice(&body).unwrap();
            received_tokens.extend(chunk.token_ids);
        }
        assert_eq!(received_tokens.len(), 4);

        let snap = handle.telemetry_snapshot();
        assert_eq!(snap.in_flight_requests, 0);
        assert!(snap.radix_cached_pages >= 4);

        shutdown.cancel();
        overlap_join.join().unwrap();
    }

    #[cfg(unix)]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn test_bureau_ipc_client_structured_json_schema_and_fsm_cache_hits() {
        use dreadnought_ipc_client::{BureauIpcClient, IpcGenerateRequest};
        use serde::Deserialize;

        #[derive(Debug, Deserialize, PartialEq)]
        struct BureauToolDispatch {
            agent: String,
            retry_limit: i64,
            escalate: bool,
        }

        let shutdown = CancellationToken::new();
        let (handle, overlap_join) = boot_test_stack(shutdown.clone());
        let sock_path = std::env::temp_dir().join(format!(
            "dreadnought_schema_ipc_{}.sock",
            std::process::id()
        ));
        let sock_bg = sock_path.clone();
        let handle_bg = handle.clone();
        let shutdown_bg = shutdown.clone();
        tokio::spawn(async move {
            let _ = ipc::serve_unix_ipc(sock_bg, handle_bg, shutdown_bg).await;
        });

        for _ in 0..25 {
            if sock_path.exists() {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }

        let bureau_client = BureauIpcClient::with_socket_path(&sock_path);
        let tool_schema = serde_json::json!({
            "type": "object",
            "properties": {
                "agent": { "enum": ["engram_search", "warden_inspect"] },
                "retry_limit": { "type": "integer" },
                "escalate": { "type": "boolean" }
            },
            "required": ["agent", "retry_limit", "escalate"]
        });

        // 1. Sub-Agent #1 submits cold schema -> compiles once (`miss_count == 1`) & emits valid JSON!
        let (call_1, turn_1): (BureauToolDispatch, _) = bureau_client
            .complete_structured(
                IpcGenerateRequest::from_text("Dispatch memory lookup", 64),
                tool_schema.clone(),
            )
            .await
            .unwrap();
        assert!(matches!(
            call_1.agent.as_str(),
            "engram_search" | "warden_inspect"
        ));
        assert_eq!(handle.schema_cache.miss_count(), 1);
        assert_eq!(handle.schema_cache.hit_count(), 0);
        assert_eq!(handle.schema_cache.len(), 1);
        // Jump-forward compressed all JSON keys/delimiters into <= 5 GPU decode steps!
        assert!(
            turn_1.ipc_frames_received <= 5,
            "expected <= 5 frames, got {} for text: {}",
            turn_1.ipc_frames_received,
            turn_1.emitted_text
        );

        // 2. Sub-Agent #2 submits the same schema -> instant `AHashMap` RwLock cache hit (`hit_count == 1`)!
        let (call_2, _turn_2): (BureauToolDispatch, _) = bureau_client
            .complete_structured(
                IpcGenerateRequest::from_tokens(vec![72, 105, 33], 64),
                tool_schema,
            )
            .await
            .unwrap();
        assert_eq!(call_2, call_1);
        assert_eq!(handle.schema_cache.miss_count(), 1);
        assert_eq!(handle.schema_cache.hit_count(), 1);

        shutdown.cancel();
        overlap_join.join().unwrap();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn test_dreadnought_top_http_poller_and_ansi_cockpit_rendering() {
        let shutdown = CancellationToken::new();
        let (handle, overlap_join) = boot_test_stack(shutdown.clone());
        let app = build_http_router(handle.clone());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        let srv_shutdown = shutdown.clone();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app)
                .with_graceful_shutdown(async move {
                    srv_shutdown.cancelled().await;
                })
                .await;
        });

        // Submit two identical prompts so the second hits RadixCache (`radix_hit_rate > 0.0`)!
        for _ in 0..2 {
            let (_id, mut rx) = handle
                .submit_streaming(
                    vec![10, 11, 12, 13, 14, 15, 16, 17],
                    dreadnought_sched::SamplingParams {
                        max_new_tokens: 2,
                        ..Default::default()
                    },
                    None,
                )
                .unwrap();
            while rx.recv().await.is_some() {}
        }

        // Poll `/v1/dreadnought/telemetry` using `dreadnought top`'s raw TCP HTTP client
        let mut snap = top::fetch_telemetry_http(&addr).await.unwrap();
        assert!(snap.radix_cached_pages >= 2);
        assert!(snap.radix_hit_rate > 0.0);

        let mut tui = top::TopDashboardState::default();
        tui.ingest(&snap);

        // Simulate monotonic RSI promotion to Gen #1 at 214.5 tok/s
        snap.active_policy.generation = 1;
        snap.active_policy.measured_tps = 214.5;
        snap.speculative_alpha = 0.78;
        tui.ingest(&snap);

        let rendered = tui.render_ansi_frame(&addr, Some(&snap));
        assert!(rendered.contains("214.5 tok/s"));
        assert!(rendered.contains("78.0 %"));
        assert!(rendered.contains("RSI PROMOTED -> Gen #1"));

        shutdown.cancel();
        overlap_join.join().unwrap();
    }
}
