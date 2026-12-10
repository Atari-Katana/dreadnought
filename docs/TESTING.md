# Testing & Verification Suite

All unit, integration, numerical oracle, hardware CUDA, HTTP API, launcher child-process, certification, and CLI tool tests run under standard Cargo test harnesses and the automated repository gate `scripts/audit_repo.py`.

## Full Verification Gate

```bash
cargo build --bins
python3 scripts/audit_repo.py --full
```

`audit_repo.py --full` enforces:
1. Every source/test/script file (`*.rs`, `*.cu`, `*.cuh`, `*.py`, `*.ts`, `*.tsx`, `*.js`, `*.mjs`, `*.sh`) is `<= 500` lines.
2. Zero prohibited filenames (`utils.rs`, `helpers.rs`, `common.rs`, `misc.rs`, `everything.rs`).
3. Strictly acyclic 7-tier crate dependency DAG.
4. Zero placeholder macros (`todo!()`, `unimplemented!()`).
5. `cargo fmt --all -- --check`.
6. `cargo clippy --workspace --all-targets -- -D warnings`.
7. `cargo test --workspace`.

## Test Coverage by Crate

| Crate / App | Test Suites | Focus |
|---|---|---|
| `infernix-core` | `cuda_hardware`, `geometry_and_storage` | Driver discovery, streams/events, pinned/device copies, graphs, arena pool, weight geometries & KV layouts |
| `infernix-artifact` | `container_roundtrip`, `codecs_and_adapters` | v3 single/sharded roundtrip, adversarial rejects, codecs, Safetensors, PEFT, ablate |
| `infernix-text` | `tokenizer_and_jinja`, `grammar_constraints` | GPT-2 bytes, BPE merges, NFC, Jinja2 chat templates, GBNF/Regex/JSON Schema bitmasks |
| `infernix-media` | `media_pipeline`, `media_remote_video` | PNG/JPEG/WebP/GIF/BMP decode, smart resize, spatial patchify, PDFium integration, SSRF-guarded single-flight remote fetch, `ffprobe`/`ffmpeg` video decode |
| `infernix-ops` | `ops_elementwise_norm_rope`, `ops_attention_gdn_sampling`, `ops_adapters_and_mix`, `ops_linear_quantized`, `ops_linear_tiled`, `ops_kv_quant`, `ops_linear_tc_and_fused`, `ops_mixer_ggml_lossless` | Live GPU NVRTC kernels vs FP64 CPU reference: BF16 & quantized TC GEMM, vec4 GEMV, fused `linear_*`, all 8 quantized KV profiles, fused mixer projections, 13 GGML layouts, bit-exact lossless ops |
| `infernix-models` | `configs_and_ablate`, `qwen3_5_gpu`, `qwen4_gpu`, `inkling2_vision_gpu`, `drafter_gpu`, `quant_kv_and_fused_gpu` | Config parse, weight load, full GPU forward logits vs FP64 oracle, all 8 quantized KV codecs + rollback, reusable `ForwardScratch` + fused `linear_swiglu`/`linear_add`, plus `Mtp`/`DFlash2`/`DSpark`/`DSpine` drafters |
| `infernix-runtime` | `scheduler_and_capacity`, `prefix_and_offload`, `engine_gpu_e2e` | Sizing, scheduling, prefix radix/persist, offload LFRU, multi-lane GPU engine |
| `infernix-product` | `config_and_options` | TOML scoping, CLI precedence, secret redaction, formatters |
| `infernix-serving` | `http_api_gpu`, `tools_and_citations`, `tools_and_citations_http`, `compact_http_gpu` | Auth, CORS, OpenAI Chat/Responses (incl. real GPU compaction), Anthropic Messages, Decide, Score, tool calls/SSE, `ToolLoopGuard`, regex/BM25 deferred tool search, citations |
| `infernix-launcher-core` | `unit_logic`, `live_download_and_hub` | Routing globs, API key SHA-256, atomic store, artifact scanner; live GitHub Releases & HF Hub probes + local HTTP `Range` pause/resume & streaming SHA-256 verification |
| `infernix-launcher` | `launcher_e2e` | Child `infernix-serve` spawn/proxy/auth/telemetry/usage/unload + embedded WebUI |
| `infernix-certify` | `llama_kld_test` | `_logits_` binary roundtrip/rejects, BF16/softcap rounding, FP64 KLD oracle, `llama-compare`/`llama-rows` CLI E2E (5/5 passing) |
| `infernix-tools` | `tools_e2e`, `hf_convert_e2e`, `hf_convert_variants` | Raw HF `Qwen3_5*` & normalized Safetensors->v3 convert (`bf16`/`fp32`/`fp8`/`q8`/`q4`/`nvfp4`), MoE/Vision/resource checks, inspect/validate, live `bench-gpu`, GPU `linear` codec checks |
