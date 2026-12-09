# Infernix Verification Strategy

This strategy implements Phase 11 (Continuous Correctness & Robustness Audits) and Phase 12 (Multi-Tier Testing) against `Wallawalla47/Infernix` (`262596f`).

---

## 1. Automated Enforcement Gate (Runs on Every Milestone)

Implemented in `scripts/audit_repo.py` (invoked in CI and pre-commit/milestone audits):
1. **500-Line Limit**: Reject any non-vendored source file (`*.rs`, `*.cu`, `*.cuh`, `*.py`, `*.ts`, `*.tsx`, `build.rs`, `*.sh`) exceeding 500 lines; warn at `> 400` lines.
2. **Formatting & Lints**: `cargo fmt --all -- --check` and `cargo clippy --workspace --all-targets -- -D warnings`.
3. **Prohibited Placeholder Scan**: Reject `todo!()`, `unimplemented!()`, `FIXME`, `PLACEHOLDER`, fake/mock inference engines, and stubbed `Ok(())` returns in production crates.
4. **Dependency DAG Check**: Verify `Cargo.toml` crate edges match the strictly acyclic tiers in `docs/RUST_ARCHITECTURE.md`.
5. **CUDA Kernel Audit**: Verify `sm_120a` PTX/cubin builds cleanly; inspect stack/local memory bounds and PDL pre-wait global loads against allowlists.

---

## 2. Independent Mathematical & Numerical Oracles

Per `docs/maintainer/op-development.md` and `docs/maintainer/lossless-route.md`, **no kernel is qualified against another GPU kernel**. Every Op is tested on real hardware (`RTX 5060 Ti`, `sm_120a`) against an independent CPU `f64` / exact big-integer / arbitrary-precision reference oracle written in Rust:
- **Direct & Quantized Weight Decoders**: Bit-exact decode oracle for all 28 `QType` formats and 16 `QuantLayout`s (including NVFP4 E2M1/E4M3FN, MXFP8 UE8M0, Q2..Q8, all 12 GGUF formats, `bf16_p12`, `q8_tiles16`).
- **KV Codecs**: Bit-exact roundtrip oracle for `bf16`, `bf16p`, and deterministic encoding/decoding oracle for `int8`, `fp8`, `nvfp4`, `k8v4`, `vq2` (Hadamard H256 + 512 codebook + recent-768 INT8 window), and `k4v2`.
- **Linear & Fused Projections**: `f64` reference GEMM/GEMV + fused SwiGLU / residual add / GDN input / LoRA term / direction-cut tests across single-column, small-T, wide-T, and `A16`/`A8`/`A4` policies.
- **Attention & SSM**: `f64` reference GQA attention (with causal, sliding-window + relative-bias + sink, QSA sparse selection, and speculative tree ancestor masks) and `f64` Gated DeltaNet / causal conv1d / TreeWY closed-form vs step-by-step walk equivalence.
- **Speculative & Sampling**: Exact RNG Philox/counter-key determinism (`(seed, pos, purpose, sub_key)`), Gumbel-max invariance, chain/tree rejection sampling distribution checks, UniVer optimal-transport acceptance, and DFlash2 / DSpark / DSpine candidate selectors.
- **Lossless Route (`--lossless`)**: Bit-exact check against independent `f64`/exact-rational reference implementing IEEE round-to-nearest-even per operation boundary.

---

## 3. Binary Artifact & Adapter Compatibility Tests

- **v3 Container Parser & Sharding**: Construct valid single-file and multi-part `.infernix` / `.ninfer` fixtures (including objects spanning 4096-aligned shard boundaries, `parts` bindings, companion `dflash2` targets, standalone `dspine` artifacts) and verify bit-identical materialization.
- **Malformed & Adversarial Inputs**: Truncated headers, bad magics, mismatched `artifact_id`, overlapping object ranges, path traversal in `files[].path` (`../`, `/`, `\`, `C:part`), out-of-bounds `Part` ranges, unknown encodings, NaN scales in NVFP4/MXFP8.
- **PEFT LoRA, Loop & Ablate Sidecars**: Test `safetensors` parser, `rsLoRA`, rank > 128 rejections, `ablate-direction-v3` loading and gate scoring.

---

## 4. Runtime, Scheduler, Prefix Cache & Concurrency Tests

- **Scheduler & Fairness**: Concurrent 1–8 lane execution, bounded wait queue overload/timeout, finite bypass (`<= C`), `/v1/decide` priority queueing and reserved `decision_lanes`, 30s service-turn preemption, and exact Replay recovery (verifying no duplicate output deltas or budget double-counting).
- **Hybrid Prefix Cache**: `xxh3_64` forced hash-collision rejection (must verify exact tokens + media keys), Device LRU eviction, Host GDSF + dead-KV eviction, queue holds, tool-call holds, `next_turn_prefill` idle preemption, persistent save/restore + `PrefixCacheSaveControl::abandon()`, and SSD tier `O_DIRECT` write budget + image codec roundtrip.
- **Cancellation & Fault Recovery**: Mid-queue, mid-bind, mid-prefill, and mid-decode cancellation; simulated `DeviceMemoryExhausted` recovery without losing queued requests.

---

## 5. Text, Media, Serving API, CLI & Launcher Tests

- **Text**: Tokenizer parity against Hugging Face `tokenizer.json` for Qwen3.5, Qwen4 (`ignore_merges`), and Inkling 2; Jinja2 rendering + role lowering vs Python `jinja2` oracle; GBNF/Regex/JSON Schema FSM token masking & dead-end handling.
- **Media**: JPEG (matching Pillow output), PNG, FFmpeg video frame extraction, PDFium (when installed), single-flight cache deduplication, and media budget limits.
- **Serving HTTP Loopback**: Full request/response & SSE streaming tests for `/v1/chat/completions`, `/v1/responses` (`input_tokens`, `GET`/`DELETE`/`input_items`, WebSocket `426`), `/v1/messages` (`count_tokens`, tool search), `/v1/decide`, `/v1/score`, `/v1/models`, `/health`, `/metrics`, `/monitor`, `/slots`, `/v1/v1/...` prefix, bearer auth, tool-loop guard, and client-specific options (Claude Code, Codex, Zed, Copilot).
- **CLI & Launcher**: Option parsing parity (`--config` TOML + CLI precedence, `--plan` exit codes `0`/`1`/`3`), child `infernix-serve` spawn/stop/watchdog/death-with-parent tests, proxy model switching, HF download resume/SHA-256 verification, and WebUI TypeScript/build checks.

---

## 6. Real-Model & Comparative Performance Protocol

- Run end-to-end inference, perplexity (`infernix-perplexity`), and certification (`infernix-certify`) on real v3 `.infernix`/`.ninfer` artifacts that fit within the local host's 16 GiB VRAM / 31 GiB RAM (or CPU/SSD offloaded tiers where supported).
- Measure TTFT, prefill tok/s, decode tok/s (C=1..8), prefix-cache hit latency, and VRAM/RAM usage against the C++ reference on identical hardware, artifacts, and options, documenting both gains and regressions.
- Any model too large for the local 16 GiB VRAM RTX 5060 Ti without host/SSD offload will be explicitly reported as hardware-capacity-bound rather than mocked or simulated.
