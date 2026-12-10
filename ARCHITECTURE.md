# ARCHITECTURE.md

Synchronized summary of [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and workspace boundaries enforced by [scripts/audit_repo.py](scripts/audit_repo.py).

## 7-Tier Strictly Acyclic Workspace

| Tier | Workspace Members | Responsibility |
|---|---|---|
| **Tier 0** | `crates/infernix-core` | Dynamic CUDA Driver (`libcuda.so.1`/`nvcuda.dll`) & NVRTC (`libnvrtc.so`/`nvrtc64_*.dll`), streams/events/graphs/VMM/arenas, 8 KV storage schemas, weight/GGML geometries, `#[cfg(unix)]`/`#[cfg(windows)]` direct I/O, host RAM telemetry |
| **Tier 1** | `crates/infernix-artifact`, `crates/infernix-ops`, `crates/infernix-text`, `crates/infernix-media` | `.infernix` v3 containers/codecs/Safetensors/LoRA/ablate; 22 `.cu`/`.cuh` NVRTC modules (17 `.cu` + 5 `.cuh`: Tensor Core BF16/quantized GEMM, vec4 GEMV, fused `linear_*`, quantized KV, mixer, GGML, lossless); BPE/Jinja2/grammars; image, SSRF-guarded remote fetch, PDFium & FFmpeg video preprocessing |
| **Tier 2** | `crates/infernix-models` | `Qwen3_5`, `Qwen4`, `Inkling2` configs, weights, forward passes, vision tower, neural drafters (`Mtp`, `DFlash2`, `DSpark`, `DSpine`), ablation & LoRA wiring |
| **Tier 3** | `crates/infernix-runtime` | Thread-bound CUDA `Engine`, `Engine::plan()`, 1–8 lanes, FIFO + decision priority scheduling, radix/persistent prefix cache, LFRU expert offload, N-gram + neural drafter rollback, causal scoring |
| **Tier 4** | `crates/infernix-product` | Shared TOML `[cli]`/`[serve]` schema, flag precedence, formatting & color logging |
| **Tier 5** | `crates/infernix-serving`, `crates/infernix-launcher-core` | Axum OpenAI Chat/Responses (store/cancel/compaction)/Anthropic Messages/tools/citations/`decide`/`score`; process-isolated supervisor, resumable SHA-256 downloader, HF Hub & routing proxy |
| **Tier 6** | `apps/infernix`, `apps/infernix-serve`, `apps/infernix-launcher`, `apps/infernix-perplexity`, `apps/infernix-certify`, `apps/infernix-tools` | 6 native binaries including React 19 single-file WebUI, IQS-2/`llama-kld` certifier, and pure-Rust HF-to-v3 quantized converter |

## Invariants
1. **Launcher Process Isolation:** `infernix-launcher-core` never depends on `infernix-models` or `infernix-runtime`; it supervises `infernix-serve` over loopback HTTP+SSE.
2. **Thread-Bound CUDA Context:** Each `Engine` owns a dedicated OS thread holding `CudaContext`, `KernelCache`, weights, and KV/recurrent arenas.
3. **File Organization:** All **274** tracked source, kernel, script, and test files are strictly `<= 500` lines (`max = 490` lines) with single functional responsibilities and zero catch-all files.
