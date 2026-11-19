# MASTER FABRICATION SPEC: DREADNOUGHT 1.0 (100% RUST INFERENCE ENGINE)

## 0. MISSION & NON-NEGOTIABLE GUARDRAILS
Materialize, compile, and pass all unit and integration tests for **Dreadnought 1.0**: a 100% pure-Rust, SGLang-inspired LLM inference engine with RadixAttention KV prefix caching, zero-overhead CPU/GPU overlap continuous batching, pure-Rust JSON Schema jump-forward FSM constrained decoding, Draft-Target tree speculative decoding (SpecInfer), persistent `redb` kernel autotuning, Recursive Self-Improvement (RSI) with anchor logit-parity guards, and a 180-second preemptive idle maintenance Warden (including Stage 1b Qdrant Engram prefix pre-warming).

### Hard Execution Rules
1. **Zero Stubs or Placeholders:** Never emit `todo!()`, `unimplemented!()`, `// ... rest of code`, or empty method bodies.
2. **Strict Topological Build Loop:** Build and verify **one crate at a time** in the exact 10-phase topological order.
3. **Host-First Default Feature Gate:** Default `cargo test --workspace` MUST pass 100% on CPU/host-backed memory; CUDA/NVRTC/CubeCL paths sit cleanly behind `#[cfg(feature = "cuda")]`.
4. **Acyclic Crate DAG:** Never introduce circular crate dependencies.

## 1. WORKSPACE TOPOLOGY & DEPENDENCY DAG
```text
dreadnought/
├── Cargo.toml
└── crates/
    ├── dreadnought-core/       # [Layer 0] DType, Shape, KvSlabAllocator, EngineState, MappedWeights, GgufTokenizer, IncrementalUtf8Decoder
    ├── dreadnought-radix/      # [Layer 1: core] RadixTree, RadixCache, PrefixLease, LRU leaf eviction, compaction remap, hit_rate
    ├── dreadnought-autotune/   # [Layer 1: core] HardwareFingerprint, TuningKey, KernelTileConfig, redb ProfileStore, AutotuneEngine
    ├── dreadnought-rsi/        # [Layer 1: core] WorkloadTrace, TraceRingBuffer, NelderMeadMutator, redb LineageStore, RsiPipeline
    ├── dreadnought-sched/      # [Layer 2: core, radix] VocabBitmask, CompressedFsm, json_schema compiler, ContinuousBatcher, OverlapRuntime
    ├── dreadnought-speculate/  # [Layer 3: core, sched] DraftTree, PackedTreeBatch (u64 causal mask), SpecInfer verify, SpeculativeDecodeEngine
    ├── dreadnought-warden/     # [Layer 2: core, radix, autotune, rsi] 180s IdleWarden, Stage 1b EngramWarmManager, QdrantEngramAdapter
    ├── dreadnought-kernels/    # [Layer 4: core, autotune, sched, speculate, rsi, warden] NVRTC PTX hot registry, Q4_K/Q6_K/Q8_0, LlamaQwenModelRunner, DualModelPrefixKvPopulator, LiveModelSandboxReplayRunner, LiveKernelBenchRunner
    ├── dreadnought-ipc-client/ # [Layer 1: core] BureauIpcClient, keep-alive Unix socket pool, AgentTurnSession, AcousticCadenceAdapter
    └── dreadnought-server/     # [Layer 5: all engine crates] SchemaFsmCache, Axum OpenAI SSE + SGLang HTTP, Unix IPC, `dreadnought top`
```
