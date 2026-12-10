# IMPLEMENTATION_BACKLOG.md

Prioritized backlog tracked under [AGENTS.md](AGENTS.md) §3 (`NOT INSPECTED | ANALYZED | PLANNED | IN PROGRESS | IMPLEMENTED | TESTED | VERIFIED | BLOCKED | INCOMPLETE`).

## 1. Completed in Recent Waves (Wave 4)
- [x] **TESTED** — Native HF -> `.infernix` v3 conversion (`hf_config.rs`, `hf_tensors.rs`, `hf_resources.rs`) verified E2E on `SoftMaxRD/Qwen3.5-0.8B-Kurdish-Sorani` without Python `<REF>/tools/convert`.
- [x] **TESTED** — Full `#[cfg(windows)]` portability (`direct_io_win.rs`, Win32 memory/CPU/PID/termination, `.exe` lookups, drive enumeration, `render_launch_script_ps1`, `pdfium.dll`) verified via `cargo check --workspace --all-targets --target x86_64-pc-windows-gnu`.
- [x] **TESTED** — Split `downloads.rs` (`235` lines) + `download_worker.rs` (`279` lines) cleanly below 500 lines.
- [x] **TESTED** — Quantized KV-cache GPU kernels (all 8 profiles), `M < 8` vec4 BF16 decode GEMV + quantized Tensor Core `mma.sync` GEMM + fused `linear_{add,pair,swiglu}`, fused mixer projections, GGML GPU kernels (13 layouts), and deterministic lossless ops (`ops_kv_quant`, `ops_linear_tc_and_fused`, `ops_mixer_ggml_lossless`).
- [x] **TESTED** — Remote HTTP(S) media fetch (SSRF + redirect pinning, byte caps, single-flight `RemoteMediaCache`) and real FFmpeg/FFprobe video decoding (`media_remote_video`).
- [x] **TESTED** — Real GPU `Engine`-backed `/v1/responses/compact` conversation summarization + `501` causal-scoring gate (`compact_http_gpu`).
- [x] **TESTED** — Canonical v3 `uses` graph emission and fused-parent `parts`/`range` packing (`hf_packing.rs`, `hf_mixers.rs`, `hf_moe.rs`) + quantized `QuantizedRowSlice` `linear_swiglu` dispatch (`moe_dispatch.rs`), validated on RTX 5060 Ti (`hf_packing_and_uses`) and `<REF>/tools/artifact/inspect.py --json --bindings`.

## 2. Open External Verification / Optional Scope
| ID | Item | Status | Owner / Blocker |
|---|---|---|---|
| BL-01 | Side-by-side C++20/CUDA (`<REF>`) timing & KLD comparison at supported `<REF>` geometry (`H=2048/5120`) | `INCOMPLETE` | C++ `<REF>` built (`858/858` with CUDA `13.4.3`), and Rust artifacts now emit full v3 `uses` + fused parents passing `<REF>/tools/artifact/inspect.py`, but `<REF>` rejects `0.8B` (`H=1024`) and no `27B`/`35B-A3B` weights are staged locally |
| BL-02 | Multi-GB (`9B+`), MoE host/SSD-offloaded, `Qwen4`, `Inkling2`, and companion drafter HF checkpoint end-to-end validation | `INCOMPLETE` | No multi-GB checkpoints staged (`Wallawalla47/Qwen3.5-9B-Infernix` HTTP 404) |
| BL-03 | Physical Windows GPU host runtime test (`DirectIO`, `nvcuda.dll`, `nvrtc64_*.dll`, `infernix-launcher.exe`) | `INCOMPLETE` | Linux-only host (`x86_64-pc-windows-gnu` cross-compile check passes) |
| BL-04 | Optional server-side external tool execution loop & PyTorch ablation sidecar fitting in pure Rust | `BLOCKED` | Client-driven tool loop matches serving contract; `ablate.py` uses PyTorch |
