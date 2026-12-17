# ARCHITECTURE.md

Synchronized summary of [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and workspace boundaries enforced by [scripts/audit_repo.py](scripts/audit_repo.py).

## 7-Tier Strictly Acyclic Workspace

| Tier | Workspace Members | Responsibility |
|---|---|---|
| **Tier 0** | `crates/infer-core` | Dynamic CUDA Driver (`libcuda.so.1`/`nvcuda.dll`) & NVRTC (`libnvrtc.so`/`nvrtc64_*.dll`), streams/events/graphs/VMM/arenas, 8 KV storage schemas, weight/GGML geometries, `#[cfg(unix)]`/`#[cfg(windows)]` direct I/O, host RAM telemetry, and canonical `tuning` registry (**197** live descriptors, validator, `ArcSwap`/`RwLock` store, atomic JSON/TOML persistence) |
| **Tier 1** | `crates/infer-artifact`, `crates/infer-ops`, `crates/infer-text`, `crates/infer-media` | `.infer` v3 lock-free `OnceLock` containers/codecs/Safetensors/LoRA/ablate; `.cu`/`.cuh` NVRTC modules (2-stage TC BF16/quantized GEMM, 128-bit & 2-row NVFP4/BF16 GEMV, `EV128` elementwise, `linear_fused`, `sampling_helpers.cuh`, `kv_cache_fast.cuh` + Split-K KV, `dk128` GDN, mixer, GGML, lossless); BPE/`UndoMatcher` grammars; image, SSRF-guarded remote fetch, PDFium & FFmpeg video preprocessing |
| **Tier 2** | `crates/infer-models` | `Qwen3_5`, `Qwen4`, `Inkling2` configs, weights, forward passes, vision tower, neural drafters (`Mtp`, `DFlash2`, `DSpark`, `DSpine`), ablation & LoRA wiring |
| **Tier 3** | `crates/infer-runtime` | Thread-bound CUDA `Engine`, `Engine::plan()`, 1–8 lanes, FIFO + decision priority scheduling, radix/persistent prefix cache, LFRU expert offload, N-gram + neural drafter rollback, causal scoring |
| **Tier 4** | `crates/infer-product` | Shared TOML `[cli]`/`[serve]` schema, flag precedence, formatting & color logging |
| **Tier 5** | `crates/infer-serving`, `crates/infer-launcher-core` | Axum OpenAI Chat/Responses (store/cancel/compaction)/Anthropic Messages/tools/citations/`decide`/`score`; process-isolated supervisor, resumable SHA-256 downloader, HF Hub & routing proxy |
| **Tier 6** | `crates/infer-autotune` | Empirical universal autotuner covering all **197** descriptors across **44** tuner families with live CUDA event timing, numerical verification oracle guards, hardware bandwidth/latency probing, and domain microbenchmarks |
| **Tier 7** | `apps/infer`, `apps/infer-serve`, `apps/infer-launcher`, `apps/infer-perplexity`, `apps/infer-certify`, `apps/infer-tools` | 6 native binaries including React 19 single-file WebUI, IQS-2/`llama-kld` certifier, pure-Rust HF-to-v3 quantized converter, and `infer-tools autotune` CLI (`run`/`list`/`show`/`verify`/`set`/`reset`) |

## Invariants
1. **Launcher Process Isolation:** `infer-launcher-core` never depends on `infer-models` or `infer-runtime`; it supervises `infer-serve` over loopback HTTP+SSE.
2. **Thread-Bound CUDA Context:** Each `Engine` owns a dedicated OS thread holding `KernelCache`, weights, `LaneState` (including `DecodeGraphState`), KV/recurrent arenas, `CudaStream`, and `CudaContext` (dropped last).
3. **File Organization:** All source, CUDA kernel, script, and test files are strictly `<= 500` lines (`max = 500` lines, enforced by `scripts/audit_repo.py`) with single functional responsibilities and zero catch-all files.
4. **Performance Audit Trail:** 10-cycle empirical optimization register, machine-readable `benchmark_history.json`, Markdown summary, engineering journal, and final report live in [docs/performance/](docs/performance/final_performance_report.md).
