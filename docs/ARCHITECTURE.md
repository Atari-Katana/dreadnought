# Architecture Overview

Infer is structured as a strictly acyclic 7-tier Cargo workspace (`CRATE_TIERS` enforced by `scripts/audit_repo.py`):

| Tier | Crates | Responsibility |
|---|---|---|
| 0 | `infer-core` | CUDA driver (`libcuda.so.1`/`nvcuda.dll`), NVRTC (`libnvrtc.so`/`nvrtc64_*.dll`), device memory, streams/events, KV formats, weight geometry, `#[cfg(unix)]`/`#[cfg(windows)]` direct I/O, host RAM/VRAM |
| 1 | `infer-artifact`, `infer-ops`, `infer-text`, `infer-media` | Binary formats, GPU kernels (Tensor Core/vec4/quant KV/mixer/GGML/lossless), tokenizers/Jinja/grammars, image, SSRF-safe remote fetch, FFmpeg video & PDFium preprocessing |
| 2 | `infer-models` | Config parsing, weight loading, KV/GDN/loop state buffers, forward passes |
| 3 | `infer-runtime` | Asynchronous worker thread, 1–8 execution lanes, prefix cache, expert offload, N-gram and neural drafter speculative decode, causal scoring |
| 4 | `infer-product` | Shared TOML config parsing, CLI/Serve option schemas, console formatters |
| 5 | `infer-serving`, `infer-launcher-core` | HTTP inference API (`infer-serving`) and separate process supervisor (`infer-launcher-core`) |
| 6 | `apps/infer`, `infer-serve`, `infer-launcher`, `infer-perplexity`, `infer-certify`, `infer-tools` | Native CLI & GUI executables |

## Architectural Invariants

1. **Process Isolation for Launcher**: `infer-launcher-core` NEVER depends on `infer-runtime` or `infer-models`. It spawns `infer-serve` as an isolated child OS process and communicates exclusively over loopback HTTP + SSE (`127.0.0.1:<port>`).
2. **Thread-Bound CUDA Context**: `Engine` owns a dedicated worker thread holding the primary `CudaContext`, `CudaStream`, `KernelCache`, resident model weights, and KV/recurrent arenas. Request threads submit bounded work items via `Mutex<WorkerQueue>` + `Condvar`.
3. **File & Module Discipline**: Every source file targets 250–400 lines (hard cap 500 lines; max observed `490` lines across 274 tracked files), one functional responsibility per file, zero catch-all utility files. Root `AGENTS.md` §11 state files (`PROJECT_STATUS.md`, `FEATURE_PARITY_MATRIX.md`, `IMPLEMENTATION_BACKLOG.md`, `ARCHITECTURE.md`, `FILE_RESPONSIBILITIES.md`, `VERIFICATION_LOG.md`, `KNOWN_LIMITATIONS.md`) stay synchronized with `docs/`.

See [RUST_ARCHITECTURE.md](RUST_ARCHITECTURE.md) and [PORTING_SPECIFICATION.md](PORTING_SPECIFICATION.md) for pre-implementation design notes.
