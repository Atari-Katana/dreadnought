# Infernix (Native Rust Reimplementation)

Native Rust 2024 reimplementation of [Infernix](https://github.com/Wallawalla47/Infernix) — a modular, single-binary/multi-crate LLM inference engine, HTTP API server, supervised process launcher with embedded React 19 WebUI, and quality/benchmarking suite targeting NVIDIA CUDA GPUs (`sm_120a` Blackwell and CUDA 12.9+ / NVRTC).

## Workspace Crates & Executables

- **`crates/infernix-core`** (`Tier 0`): CUDA Driver API & NVRTC FFI, streams/events, pinned host & device memory pools, CUDA graphs, KV-cache formats, weight geometries, `#[cfg(unix)]`/`#[cfg(windows)]` direct I/O, host RAM/VRAM telemetry.
- **`crates/infernix-artifact`** (`Tier 1`): `.infernix`/`.ninfer` v3 container reader/writer, Safetensors reader, dense & expert-bank weight codecs, PEFT LoRA & `ablate-direction-v3` sidecar loaders.
- **`crates/infernix-text`** (`Tier 1`): Byte-level BPE tokenizers (`Qwen`, `Qwen4` tiktoken `ignore_merges`, `Inkling`), incremental UTF-8 decoder, Jinja2 chat templates, GBNF / JSON Schema / Regex / Choice constrained decoding bitmasks.
- **`crates/infernix-media`** (`Tier 1`): Image/PDF/video preprocessing, PNG/JPEG/WebP/GIF/BMP decoding, SSRF-guarded remote HTTP(S) single-flight fetch, `ffprobe`/`ffmpeg` video decoding, smart resize, spatial patchify, dynamic PDFium rasterization (`libpdfium.so`/`pdfium.dll`).
- **`crates/infernix-ops`** (`Tier 1`): NVRTC CUDA `.cu`/`.cuh` kernel suite (`linear_tiled` BF16 `mma.sync`, `M < 8` vec4 GEMV, quantized Tensor Core GEMM & fused `linear_{add,pair,swiglu}`, 8-profile quantized KV append/attention, GDN recurrence, RoPE, RMSNorm, fused mixer projections, 13 GGML layouts, MoE routing top-k/combine, adapters, sampling, bit-exact lossless deterministic ops).
- **`crates/infernix-models`** (`Tier 2`): `Qwen3_5ForCausalLM`, `Qwen3_5MoeForCausalLM`, `Qwen4ExpForCausalLM`, `Qwen4MoeForCausalLM`, `Inkling2LoopForCausalLM` configs, tensor bindings, forward execution, vision tower, neural speculative drafters (`Mtp`, `DFlash2`, `DSpark`, `DSpine`), and LoRA/ablate wiring.
- **`crates/infernix-runtime`** (`Tier 3`): Multi-lane `Engine`, `Engine::plan()`, FIFO + decision priority scheduling, radix/persistent prefix cache, host LFRU expert offloading, N-gram & neural drafter speculative verify & rollback, causal scoring.
- **`crates/infernix-product`** (`Tier 4`): TOML `[cli]`/`[serve]` configuration, CLI precedence, log formatting.
- **`crates/infernix-serving`** (`Tier 5`): Axum OpenAI Chat/Responses, Anthropic Messages, tool-call parsing & SSE deltas, `ToolLoopGuard`, bounded NFA regex & Okapi BM25 deferred tool search, Anthropic document citations, `/v1/decide`, `/v1/score`, `/metrics`, `/monitor`, `/slots`.
- **`crates/infernix-launcher-core`** (`Tier 5`): Child `infernix-serve` OS supervisor, HF Hub client & resumable SHA-256 downloader, model routing proxy, hardware telemetry, API keys & WebUI management API.
- **`apps/`** (`Tier 6`): `infernix`, `infernix-serve`, `infernix-launcher`, `infernix-perplexity`, `infernix-certify` (IQS-2 + `llama-kld` `_logits_` parity), `infernix-tools` (pure-Rust HF->v3 quantized converter & `bench-gpu`).

## Quick Start

```bash
cargo build --release --workspace --bins
./target/release/infernix-tools bench-gpu
./target/release/infernix-serve model.infernix --plan -
./target/release/infernix-launcher --no-browser
```

See [docs/BUILD.md](docs/BUILD.md), [docs/INSTALLATION.md](docs/INSTALLATION.md), [docs/TESTING.md](docs/TESTING.md), and [docs/KNOWN_LIMITATIONS.md](docs/KNOWN_LIMITATIONS.md).
