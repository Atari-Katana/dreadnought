use dreadnought_autotune::{
    AutotuneEngine, HardwareFingerprint, KernelBenchRunner, KernelTileConfig, SweepConfig,
    TuningKey,
};
use dreadnought_core::{
    DType, EnginePolicy, EngineState, KvSlabAllocator, KvSlabGeometry, MappedWeights, Result,
};
use dreadnought_ipc_client::{BureauIpcClient, IpcGenerateRequest};
use dreadnought_kernels::{
    LlamaQwenModelRunner, ModelWeights, PtxHotRegistry, SlabMemoryMover, TransformerArchConfig,
    WeightArena,
};
use dreadnought_radix::RadixCache;
use dreadnought_rsi::{
    RsiPipeline, SandboxReplayRunner, TraceReplaySample, TraceRingBuffer, WorkloadTrace,
};
use dreadnought_sched::SchedulerConfig;
use dreadnought_server::{
    build_http_router, ipc, spawn_full_engine, ByteLevelTokenizer, DreadnoughtBatchExecutor,
    ServerHandle,
};
use dreadnought_speculate::{
    DraftModelRunner, PackedTreeBatch, SpeculativeDecodeEngine, TargetTreeRunner,
};
use dreadnought_warden::{IdleWarden, WardenConfig};
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio_util::sync::CancellationToken;

struct ZeroLatencyDrafter {
    vocab_size: usize,
}
impl DraftModelRunner for ZeroLatencyDrafter {
    fn forward_draft_frontier(
        &self,
        _seq_id: u64,
        frontier: &[(u16, u32, u32)],
    ) -> Result<Vec<Vec<f32>>> {
        Ok(frontier
            .iter()
            .map(|_| {
                let mut l = vec![-5.0f32; self.vocab_size];
                l[b'K' as usize] = 6.0;
                l[b'1' as usize] = 4.0;
                l[b',' as usize] = 4.5;
                l[b'}' as usize] = 4.5;
                l
            })
            .collect())
    }
}

struct ZeroLatencyTarget {
    vocab_size: usize,
}
impl TargetTreeRunner for ZeroLatencyTarget {
    fn verify_packed_trees(&self, packed: &PackedTreeBatch) -> Result<Vec<Vec<f32>>> {
        Ok(packed
            .packed_tokens
            .iter()
            .map(|_| {
                let mut l = vec![-5.0f32; self.vocab_size];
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

struct NoopBench;
impl KernelBenchRunner for NoopBench {
    fn benchmark_tile(
        &self,
        _: &TuningKey,
        _: &KernelTileConfig,
        _: usize,
        _: usize,
        _: &CancellationToken,
    ) -> std::result::Result<(f64, f64), &'static str> {
        Ok((10.0, 100.0))
    }
}

struct NoopReplay;
impl SandboxReplayRunner for NoopReplay {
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

#[derive(Clone, Debug)]
struct RunSample {
    ttft_ms: f64,
    total_ms: f64,
    tokens: usize,
    decode_tps: f64,
    e2e_tps: f64,
}

fn summarize(label: &str, samples: &[RunSample]) {
    let mut ttfts: Vec<f64> = samples.iter().map(|s| s.ttft_ms).collect();
    let mut dtps: Vec<f64> = samples.iter().map(|s| s.decode_tps).collect();
    let mut etps: Vec<f64> = samples.iter().map(|s| s.e2e_tps).collect();
    let mut totals: Vec<f64> = samples.iter().map(|s| s.total_ms).collect();
    ttfts.sort_by(|a, b| a.total_cmp(b));
    dtps.sort_by(|a, b| a.total_cmp(b));
    etps.sort_by(|a, b| a.total_cmp(b));
    totals.sort_by(|a, b| a.total_cmp(b));
    let mid = samples.len() / 2;
    let p95 = ((samples.len() as f64 * 0.95).ceil() as usize)
        .saturating_sub(1)
        .min(samples.len() - 1);
    let toks = samples[mid].tokens;
    println!(
        "{:<42} | {:>4} tok | TTFT med {:>7.3} ms (p95 {:>7.3} ms) | Decode {:>9.1} tok/s | E2E {:>9.1} tok/s | Total {:>7.2} ms",
        label, toks, ttfts[mid], ttfts[p95], dtps[mid], etps[mid], totals[mid]
    );
}

async fn bench_ipc_turn(client: &BureauIpcClient, req: IpcGenerateRequest) -> RunSample {
    let t0 = Instant::now();
    let mut stream = client.stream_generate(&req).await.unwrap();
    let mut first_at: Option<Instant> = None;
    let mut total_tokens = 0usize;
    while let Some(chunk) = stream.next_chunk().await.unwrap() {
        if first_at.is_none() && !chunk.token_ids.is_empty() {
            first_at = Some(Instant::now());
        }
        total_tokens += chunk.token_ids.len();
    }
    let t_end = Instant::now();
    let ttft_s = first_at.unwrap_or(t_end).duration_since(t0).as_secs_f64();
    let total_s = t_end.duration_since(t0).as_secs_f64();
    let decode_s = (total_s - ttft_s).max(1e-9);
    let decode_tokens = total_tokens.saturating_sub(1).max(1);
    RunSample {
        ttft_ms: ttft_s * 1_000.0,
        total_ms: total_s * 1_000.0,
        tokens: total_tokens,
        decode_tps: (decode_tokens as f64) / decode_s,
        e2e_tps: (total_tokens as f64) / total_s.max(1e-9),
    }
}

async fn bench_http_sse_turn(addr: &str, prompt_ids: &[u32], max_new_tokens: usize) -> RunSample {
    let body = serde_json::json!({
        "input_ids": prompt_ids,
        "max_new_tokens": max_new_tokens,
        "temperature": 0.0,
        "stream": true
    })
    .to_string();
    let req = format!(
        "POST /generate HTTP/1.1\r\n\
         Host: {addr}\r\n\
         Content-Type: application/json\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\r\n\
         {body}",
        body.len()
    );
    let t0 = Instant::now();
    let mut stream = TcpStream::connect(addr).await.unwrap();
    stream.write_all(req.as_bytes()).await.unwrap();

    let mut buf = [0u8; 4096];
    let mut acc = Vec::with_capacity(16384);
    let mut first_at: Option<Instant> = None;
    let mut headers_done = false;
    loop {
        let n = stream.read(&mut buf).await.unwrap();
        if n == 0 {
            break;
        }
        acc.extend_from_slice(&buf[..n]);
        if !headers_done {
            if let Some(pos) = acc.windows(4).position(|w| w == b"\r\n\r\n") {
                headers_done = true;
                if first_at.is_none() && acc[pos + 4..].windows(5).any(|w| w == b"data:") {
                    first_at = Some(Instant::now());
                }
            }
        } else if first_at.is_none() && acc.windows(5).any(|w| w == b"data:") {
            first_at = Some(Instant::now());
        }
    }
    let t_end = Instant::now();
    let text = String::from_utf8_lossy(&acc);
    let mut total_tokens = 0usize;
    for line in text.lines() {
        if let Some(json_str) = line.strip_prefix("data: ") {
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(json_str) {
                if let Some(arr) = v.get("token_ids").and_then(|t| t.as_array()) {
                    total_tokens += arr.len();
                }
            }
        }
    }
    let ttft_s = first_at.unwrap_or(t_end).duration_since(t0).as_secs_f64();
    let total_s = t_end.duration_since(t0).as_secs_f64();
    let decode_s = (total_s - ttft_s).max(1e-9);
    let decode_tokens = total_tokens.saturating_sub(1).max(1);
    RunSample {
        ttft_ms: ttft_s * 1_000.0,
        total_ms: total_s * 1_000.0,
        tokens: total_tokens,
        decode_tps: (decode_tokens as f64) / decode_s,
        e2e_tps: (total_tokens as f64) / total_s.max(1e-9),
    }
}

fn boot_stack<D, T>(
    vocab_size: usize,
    slab: Arc<KvSlabAllocator>,
    drafter: Arc<D>,
    target: Arc<T>,
    shutdown: CancellationToken,
) -> (ServerHandle, std::thread::JoinHandle<()>)
where
    D: DraftModelRunner + 'static,
    T: TargetTreeRunner + 'static,
{
    let radix = RadixCache::new(slab);
    let policy = EnginePolicy::default();
    let state = Arc::new(EngineState::new(policy.clone()));
    let spec_engine = Arc::new(SpeculativeDecodeEngine::new(
        drafter,
        target,
        state.clone(),
        42,
    ));
    let hw = HardwareFingerprint::mock_rtx_5060_ti_16gb();
    let autotuner = Arc::new(
        AutotuneEngine::new(hw, SweepConfig::default(), Arc::new(NoopBench), None).unwrap(),
    );
    let trace_ring = Arc::new(TraceRingBuffer::new(32));
    let executor = Arc::new(DreadnoughtBatchExecutor {
        vocab_size,
        model_arch_hash: 0xB34C_4001,
        spec_engine,
        autotuner: autotuner.clone(),
        ptx_registry: Arc::new(PtxHotRegistry::new_host()),
        trace_ring: trace_ring.clone(),
        trace_seq: std::sync::atomic::AtomicU64::new(0),
    });
    let rsi = Arc::new(RsiPipeline::new(
        &policy,
        trace_ring,
        Arc::new(NoopReplay),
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
    spawn_full_engine(
        SchedulerConfig {
            max_running_seqs: 16,
            max_batch_tokens: 512,
            vocab_size,
        },
        radix,
        state,
        Arc::new(ByteLevelTokenizer::new(vocab_size)),
        executor,
        warden,
        shutdown,
    )
}

fn make_q8_0_matrix(rows: usize, cols: usize, seed: u32) -> Vec<u8> {
    assert_eq!(cols % 32, 0);
    let blocks = (rows * cols) / 32;
    let mut out = Vec::with_capacity(blocks * 34);
    let d_bits: u16 = 0x2900; // small f16 scale (~0.0156)
    for b in 0..blocks {
        out.extend_from_slice(&d_bits.to_le_bytes());
        for i in 0..32 {
            let v = (((b * 13 + i * 7 + seed as usize) % 15) as i8) - 7;
            out.push(v as u8);
        }
    }
    out
}

fn make_q4_k_matrix(rows: usize, cols: usize, seed: u32) -> Vec<u8> {
    assert_eq!(cols % 256, 0);
    let blocks = (rows * cols) / 256;
    let mut out = Vec::with_capacity(blocks * 144);
    let d_bits: u16 = 0x2500;
    let dmin_bits: u16 = 0x2000;
    for b in 0..blocks {
        out.extend_from_slice(&d_bits.to_le_bytes());
        out.extend_from_slice(&dmin_bits.to_le_bytes());
        for s in 0..12 {
            out.push(((b + s + seed as usize) % 32 + 1) as u8);
        }
        for q in 0..128 {
            out.push((((b * 11 + q * 5 + seed as usize) % 251) as u8) & 0x77);
        }
    }
    out
}

fn make_q6_k_matrix(rows: usize, cols: usize, seed: u32) -> Vec<u8> {
    assert_eq!(cols % 256, 0);
    let blocks = (rows * cols) / 256;
    let mut out = Vec::with_capacity(blocks * 210);
    let d_bits: u16 = 0x2500;
    for b in 0..blocks {
        for i in 0..128 {
            out.push(((b * 7 + i * 3 + seed as usize) % 255) as u8);
        }
        for i in 0..64 {
            out.push(((b * 5 + i + seed as usize) % 255) as u8);
        }
        for i in 0..16 {
            out.push((((b + i) % 7) as i8 + 1) as u8);
        }
        out.extend_from_slice(&d_bits.to_le_bytes());
    }
    out
}

fn write_synthetic_gguf(
    path: &Path,
    arch: &TransformerArchConfig,
    vocab_size: usize,
    seed: u32,
) {
    let h = arch.hidden_size;
    let inter = arch.intermediate_size;
    let kv_dim = arch.num_kv_heads * arch.head_dim;
    let ones_h: Vec<u8> = (0..h).flat_map(|_| 1.0f32.to_le_bytes()).collect();

    // GGML types: 0 = F32, 8 = Q8_0, 12 = Q4_K, 14 = Q6_K
    let mut tensors: Vec<(String, Vec<usize>, u32, Vec<u8>)> = vec![
        (
            "token_embd.weight".into(),
            vec![vocab_size, h],
            8,
            make_q8_0_matrix(vocab_size, h, seed + 1),
        ),
        ("output_norm.weight".into(), vec![h], 0, ones_h.clone()),
        (
            "output.weight".into(),
            vec![vocab_size, h],
            14,
            make_q6_k_matrix(vocab_size, h, seed + 2),
        ),
    ];

    for l in 0..arch.num_layers {
        let s = seed + (l as u32) * 16;
        tensors.extend([
            (format!("blk.{l}.attn_norm.weight"), vec![h], 0, ones_h.clone()),
            (
                format!("blk.{l}.attn_q.weight"),
                vec![h, h],
                12,
                make_q4_k_matrix(h, h, s + 1),
            ),
            (
                format!("blk.{l}.attn_k.weight"),
                vec![kv_dim, h],
                12,
                make_q4_k_matrix(kv_dim, h, s + 2),
            ),
            (
                format!("blk.{l}.attn_v.weight"),
                vec![kv_dim, h],
                12,
                make_q4_k_matrix(kv_dim, h, s + 3),
            ),
            (
                format!("blk.{l}.attn_output.weight"),
                vec![h, h],
                12,
                make_q4_k_matrix(h, h, s + 4),
            ),
            (format!("blk.{l}.ffn_norm.weight"), vec![h], 0, ones_h.clone()),
            (
                format!("blk.{l}.ffn_gate.weight"),
                vec![inter, h],
                12,
                make_q4_k_matrix(inter, h, s + 5),
            ),
            (
                format!("blk.{l}.ffn_up.weight"),
                vec![inter, h],
                12,
                make_q4_k_matrix(inter, h, s + 6),
            ),
            (
                format!("blk.{l}.ffn_down.weight"),
                vec![h, inter],
                12,
                make_q4_k_matrix(h, inter, s + 7),
            ),
        ]);
    }

    let mut gguf = Vec::new();
    gguf.extend_from_slice(b"GGUF");
    gguf.extend_from_slice(&3u32.to_le_bytes());
    gguf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    gguf.extend_from_slice(&0u64.to_le_bytes());
    let mut blob = Vec::new();
    for (name, shape, gtype, raw) in &tensors {
        while blob.len() % 32 != 0 {
            blob.push(0);
        }
        let off = blob.len() as u64;
        blob.extend_from_slice(raw);
        gguf.extend_from_slice(&(name.len() as u64).to_le_bytes());
        gguf.extend_from_slice(name.as_bytes());
        gguf.extend_from_slice(&(shape.len() as u32).to_le_bytes());
        for &d in shape.iter().rev() {
            gguf.extend_from_slice(&(d as u64).to_le_bytes());
        }
        gguf.extend_from_slice(&gtype.to_le_bytes());
        gguf.extend_from_slice(&off.to_le_bytes());
    }
    while gguf.len() % 32 != 0 {
        gguf.push(0);
    }
    gguf.extend_from_slice(&blob);
    std::fs::write(path, &gguf).unwrap();
}

#[tokio::main(flavor = "multi_thread", worker_threads = 4)]
async fn main() {
    #[cfg(feature = "cuda")]
    let backend_label = "CUDA GPU (RTX 5060 Ti 16GB)";
    #[cfg(not(feature = "cuda"))]
    let backend_label = "HOST CPU";

    println!("=========================================================================================================");
    println!("  DREADNOUGHT 1.0 — SINGLE-USER THROUGHPUT BENCHMARK (TTFT & TPS) [RELEASE / {backend_label}]");
    println!("=========================================================================================================\n");

    // -------------------------------------------------------------------------
    // PART 1: Full-Stack Engine & Transport Ceiling (Zero-Weight Mock Runner)
    // -------------------------------------------------------------------------
    println!("[1/3] Full-Stack Engine & Transport Overhead (Radix + OverlapRuntime + SpecTree + IPC / HTTP SSE)");
    println!("      Prompt = 128 tokens | Output = 128 tokens | 10 timed runs after 2 warmup runs\n");

    let shutdown1 = CancellationToken::new();
    let geom1 = KvSlabGeometry {
        num_pages: 512,
        tokens_per_page: 16,
        num_layers: 2,
        num_kv_heads: 4,
        head_dim: 64,
        dtype: DType::F16,
    };
    let slab1 = Arc::new(KvSlabAllocator::new_host_mock(geom1));
    let (handle1, join1) = boot_stack(
        256,
        slab1,
        Arc::new(ZeroLatencyDrafter { vocab_size: 256 }),
        Arc::new(ZeroLatencyTarget { vocab_size: 256 }),
        shutdown1.clone(),
    );

    let sock1 = std::env::temp_dir().join(format!("dn_bench_ipc_{}.sock", std::process::id()));
    let _ = std::fs::remove_file(&sock1);
    {
        let s = sock1.clone();
        let h = handle1.clone();
        let c = shutdown1.clone();
        tokio::spawn(async move {
            let _ = ipc::serve_unix_ipc(s, h, c).await;
        });
    }
    for _ in 0..50 {
        if sock1.exists() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }

    let app1 = build_http_router(handle1.clone());
    let listener1 = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let http_addr1 = listener1.local_addr().unwrap().to_string();
    {
        let c = shutdown1.clone();
        tokio::spawn(async move {
            let _ = axum::serve(listener1, app1)
                .with_graceful_shutdown(async move { c.cancelled().await })
                .await;
        });
    }

    let ipc_client = BureauIpcClient::with_socket_path(&sock1);
    let warm_prompt: Vec<u32> = (0..128).map(|i| 32 + (i % 90) as u32).collect();

    // Warmup
    for _ in 0..2 {
        let _ = bench_ipc_turn(
            &ipc_client,
            IpcGenerateRequest::from_tokens(warm_prompt.clone(), 128),
        )
        .await;
    }

    // 1a. Unix IPC — Cold unique prefix
    let mut ipc_cold = Vec::new();
    for run in 0..10u32 {
        let p: Vec<u32> = (0..128).map(|i| 32 + ((i + run * 7) % 90)).collect();
        ipc_cold.push(bench_ipc_turn(&ipc_client, IpcGenerateRequest::from_tokens(p, 128)).await);
    }
    summarize("Unix IPC (Cold 128-tok prefix)", &ipc_cold);

    // 1b. Unix IPC — Warm RadixCache prefix hit
    let mut ipc_warm = Vec::new();
    for _ in 0..10 {
        ipc_warm.push(
            bench_ipc_turn(
                &ipc_client,
                IpcGenerateRequest::from_tokens(warm_prompt.clone(), 128),
            )
            .await,
        );
    }
    summarize("Unix IPC (Warm RadixCache hit)", &ipc_warm);

    // 1c. Unix IPC — Structured JSON Schema (warm SchemaFsmCache + jump-forward)
    let schema = serde_json::json!({
        "type": "object",
        "properties": {
            "agent": { "enum": ["engram_search", "warden_inspect"] },
            "retry_limit": { "type": "integer" },
            "escalate": { "type": "boolean" }
        },
        "required": ["agent", "retry_limit", "escalate"]
    });
    // Prime schema cache
    let _ = bench_ipc_turn(
        &ipc_client,
        IpcGenerateRequest::from_tokens(warm_prompt.clone(), 64).with_json_schema(schema.clone()),
    )
    .await;
    let mut ipc_schema = Vec::new();
    for _ in 0..10 {
        ipc_schema.push(
            bench_ipc_turn(
                &ipc_client,
                IpcGenerateRequest::from_tokens(warm_prompt.clone(), 64)
                    .with_json_schema(schema.clone()),
            )
            .await,
        );
    }
    summarize("Unix IPC (JSON Schema Jump-Forward)", &ipc_schema);

    // 1d. HTTP/SSE `/generate` — Warm RadixCache prefix hit
    let mut http_warm = Vec::new();
    for _ in 0..10 {
        http_warm.push(bench_http_sse_turn(&http_addr1, &warm_prompt, 128).await);
    }
    summarize("HTTP/SSE /generate (Warm Radix hit)", &http_warm);

    let snap1 = handle1.telemetry_snapshot();
    println!(
        "\n      Telemetry: radix_hit_rate={:.1}%, spec_alpha={:.1}%, fsm_cache_hits={}\n",
        snap1.radix_hit_rate * 100.0,
        snap1.speculative_alpha * 100.0,
        snap1.fsm_cache_hits
    );

    shutdown1.cancel();
    join1.join().unwrap();
    let _ = std::fs::remove_file(&sock1);

    // -------------------------------------------------------------------------
    // PART 2: Live Quantized LlamaQwenModelRunner End-to-End (Q4_K / Q6_K / Q8_0)
    // -------------------------------------------------------------------------
    println!("[2/3] Live Quantized LlamaQwenModelRunner End-to-End over Unix IPC ({backend_label} Q4_K + Q6_K + Q8_0)");
    println!("      Model: 4 layers, hidden=512, inter=1024, 8Q/4KV heads (head_dim=64), vocab=256 (~9.7M params)");
    println!("      Prompt = 64 tokens | Output = 32 tokens | 5 timed runs\n");

    let arch_sm = TransformerArchConfig {
        hidden_size: 512,
        intermediate_size: 1024,
        num_layers: 4,
        num_q_heads: 8,
        num_kv_heads: 4,
        head_dim: 64,
        rms_norm_eps: 1e-5,
        rope_theta: 500_000.0,
        tokens_per_page: 16,
    };
    let gguf_sm = std::env::temp_dir().join(format!("dn_bench_q4k_sm_{}.gguf", std::process::id()));
    write_synthetic_gguf(&gguf_sm, &arch_sm, 256, 17);
    let mapped_sm = MappedWeights::open(&gguf_sm).unwrap();
    #[cfg(feature = "cuda")]
    let cuda_dev = cudarc::driver::CudaDevice::new(0).expect("CUDA GPU 0");
    #[cfg(feature = "cuda")]
    let arena_sm = Arc::new(WeightArena::upload_from_mmap_cuda(&mapped_sm, &cuda_dev).unwrap());
    #[cfg(not(feature = "cuda"))]
    let arena_sm = Arc::new(WeightArena::upload_from_mmap(&mapped_sm).unwrap());
    let weights_sm = ModelWeights::from_arena(arena_sm, arch_sm.num_layers).unwrap();

    let slab_geom_sm = KvSlabGeometry {
        num_pages: 256,
        tokens_per_page: 16,
        num_layers: arch_sm.num_layers,
        num_kv_heads: arch_sm.num_kv_heads,
        head_dim: arch_sm.head_dim,
        dtype: DType::F16,
    };
    let slab_sm = Arc::new(KvSlabAllocator::new_host_mock(slab_geom_sm));
    #[cfg(feature = "cuda")]
    let runner_sm = Arc::new(
        LlamaQwenModelRunner::new_cuda(cuda_dev.clone(), arch_sm.clone(), weights_sm, slab_sm.clone(), 256).unwrap(),
    );
    #[cfg(not(feature = "cuda"))]
    let runner_sm = Arc::new(
        LlamaQwenModelRunner::new(arch_sm.clone(), weights_sm, slab_sm.clone(), 256).unwrap(),
    );

    let shutdown2 = CancellationToken::new();
    let (handle2, join2) = boot_stack(
        256,
        slab_sm,
        runner_sm.clone(),
        runner_sm.clone(),
        shutdown2.clone(),
    );
    let sock2 = std::env::temp_dir().join(format!("dn_bench_ipc_q4k_{}.sock", std::process::id()));
    let _ = std::fs::remove_file(&sock2);
    {
        let s = sock2.clone();
        let h = handle2.clone();
        let c = shutdown2.clone();
        tokio::spawn(async move {
            let _ = ipc::serve_unix_ipc(s, h, c).await;
        });
    }
    for _ in 0..50 {
        if sock2.exists() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }

    let ipc_q4k = BureauIpcClient::with_socket_path(&sock2);
    let q4k_prompt: Vec<u32> = (0..64).map(|i| 32 + (i % 90) as u32).collect();

    // Warmup
    let _ = bench_ipc_turn(
        &ipc_q4k,
        IpcGenerateRequest::from_tokens(q4k_prompt.clone(), 8),
    )
    .await;

    let mut q4k_cold = Vec::new();
    for run in 0..5u32 {
        let p: Vec<u32> = (0..64).map(|i| 32 + ((i + run * 11) % 90)).collect();
        q4k_cold.push(bench_ipc_turn(&ipc_q4k, IpcGenerateRequest::from_tokens(p, 32)).await);
    }
    summarize("Q4_K 4L-512d Runner (Cold 64-tok)", &q4k_cold);

    let mut q4k_warm = Vec::new();
    for _ in 0..5 {
        q4k_warm.push(
            bench_ipc_turn(
                &ipc_q4k,
                IpcGenerateRequest::from_tokens(q4k_prompt.clone(), 32),
            )
            .await,
        );
    }
    summarize("Q4_K 4L-512d Runner (Warm Radix hit)", &q4k_warm);

    shutdown2.cancel();
    join2.join().unwrap();
    let _ = std::fs::remove_file(&sock2);
    let _ = std::fs::remove_file(&gguf_sm);

    // -------------------------------------------------------------------------
    // PART 3: Direct 1.5B-Class Layer Forward Latency (hidden=2048, inter=5632, Q4_K)
    // -------------------------------------------------------------------------
    println!("\n[3/3] Direct 1.5B-Class Q4_K Layer Compute (1 layer @ hidden=2048, inter=5632, 16Q/4KV, {backend_label})");
    let arch_1b = TransformerArchConfig {
        hidden_size: 2048,
        intermediate_size: 5632,
        num_layers: 1,
        num_q_heads: 16,
        num_kv_heads: 4,
        head_dim: 128,
        rms_norm_eps: 1e-5,
        rope_theta: 500_000.0,
        tokens_per_page: 16,
    };
    let gguf_1b = std::env::temp_dir().join(format!("dn_bench_q4k_1b_{}.gguf", std::process::id()));
    write_synthetic_gguf(&gguf_1b, &arch_1b, 256, 99);
    let mapped_1b = MappedWeights::open(&gguf_1b).unwrap();
    #[cfg(feature = "cuda")]
    let arena_1b = Arc::new(WeightArena::upload_from_mmap_cuda(&mapped_1b, &cuda_dev).unwrap());
    #[cfg(not(feature = "cuda"))]
    let arena_1b = Arc::new(WeightArena::upload_from_mmap(&mapped_1b).unwrap());
    let weights_1b = ModelWeights::from_arena(arena_1b, 1).unwrap();
    let slab_1b = Arc::new(KvSlabAllocator::new_host_mock(KvSlabGeometry {
        num_pages: 64,
        tokens_per_page: 16,
        num_layers: 1,
        num_kv_heads: 4,
        head_dim: 128,
        dtype: DType::F16,
    }));
    #[cfg(feature = "cuda")]
    let runner_1b = LlamaQwenModelRunner::new_cuda(cuda_dev, arch_1b, weights_1b, slab_1b, 128).unwrap();
    #[cfg(not(feature = "cuda"))]
    let runner_1b = LlamaQwenModelRunner::new(arch_1b, weights_1b, slab_1b, 128).unwrap();

    // Warmup 1 pass before timing (especially important for GPU clock boost & PTX cache)
    let prefill_toks: Vec<u32> = (0..64).map(|i| (i % 200) as u32).collect();
    let _ = runner_1b.prefill_sequence(99, &prefill_toks, 0).unwrap();
    let _ = runner_1b.release_sequence(99);

    // Prefill 64 tokens
    let t_pf0 = Instant::now();
    let _ = runner_1b.prefill_sequence(1, &prefill_toks, 0).unwrap();
    let pf_1l_ms = t_pf0.elapsed().as_secs_f64() * 1_000.0;

    // Decode 1 token (10 iterations)
    let mut dec_times = Vec::new();
    for step in 0..10u32 {
        let t0 = Instant::now();
        let _ = runner_1b
            .prefill_sequence(1, &[42], 64 + step)
            .unwrap();
        dec_times.push(t0.elapsed().as_secs_f64() * 1_000.0);
    }
    dec_times.sort_by(|a, b| a.total_cmp(b));
    let dec_1l_ms = dec_times[dec_times.len() / 2];
    let _ = runner_1b.release_sequence(1);
    let _ = std::fs::remove_file(&gguf_1b);

    println!(
        "      1-Layer Prefill (64 tok): {:>7.2} ms  -> Est. 28-layer TTFT (64 tok): {:>7.1} ms",
        pf_1l_ms,
        pf_1l_ms * 28.0
    );
    println!(
        "      1-Layer Decode  ( 1 tok): {:>7.2} ms  -> Est. 28-layer Decode:        {:>7.2} tok/s ({:.2} ms/tok)",
        dec_1l_ms,
        1000.0 / (dec_1l_ms * 28.0),
        dec_1l_ms * 28.0
    );
    println!("=========================================================================================================");
}
