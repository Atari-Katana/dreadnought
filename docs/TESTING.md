# Testing & Verification Suite

All unit, integration, numerical oracle, hardware CUDA, HTTP API, launcher child-process, and CLI tool tests run under standard Cargo test harnesses and the automated repository gate `scripts/audit_repo.py`.

## Full Verification Gate

```bash
cargo build --bins
python3 scripts/audit_repo.py --full
```

`audit_repo.py --full` enforces:
1. Every source/test/script file (`*.rs`, `*.cu`, `*.py`, `*.ts`, `*.tsx`, `*.sh`) is `<= 500` lines.
2. Zero prohibited filenames (`utils.rs`, `helpers.rs`, `common.rs`, `misc.rs`, `everything.rs`).
3. Strictly acyclic 7-tier crate dependency DAG.
4. Zero placeholder macros (`todo!()`, `unimplemented!()`).
5. `cargo fmt --all -- --check`.
6. `cargo clippy --workspace --all-targets -- -D warnings`.
7. `cargo test --workspace`.

## Test Coverage by Crate

| Crate / App | Test Suites | Focus |
|---|---|---|
| `infernix-core` | `cuda_hardware` | Driver discovery, streams/events, pinned/device copies, graphs, arena pool |
| `infernix-artifact` | `container_roundtrip`, `codecs_and_adapters` | v3 single/sharded roundtrip, adversarial rejects, codecs, Safetensors, PEFT, ablate |
| `infernix-text` | `tokenizer_and_jinja`, `grammar_constraints` | GPT-2 bytes, BPE merges, NFC, Jinja2 chat templates, GBNF/Regex/JSON Schema bitmasks |
| `infernix-media` | `image_preprocess` | PNG/JPEG decode, smart resize, spatial patchify |
| `infernix-ops` | `ops_elementwise_norm_rope`, `ops_attention_gdn_sampling`, `ops_adapters_and_mix` | Live GPU NVRTC kernels vs FP64 CPU reference |
| `infernix-models` | `qwen3_5_gpu`, `qwen4_gpu`, `inkling2_gpu` | Config parse, weight load, full GPU forward logits vs FP64 reference |
| `infernix-runtime` | `scheduler_and_capacity`, `prefix_and_offload`, `engine_gpu_e2e` | Sizing, scheduling, prefix radix/persist, offload LFRU, multi-lane GPU engine |
| `infernix-product` | `config_and_options` | TOML scoping, CLI precedence, secret redaction, formatters |
| `infernix-serving` | `http_api_gpu` | Auth, CORS, OpenAI Chat/Responses, Anthropic Messages, Decide, Score over live HTTP |
| `infernix-launcher-core` | `unit_logic` | Routing globs, API key SHA-256, atomic store, artifact scanner |
| `infernix-launcher` | `launcher_e2e` | Child `infernix-serve` spawn/proxy/auth/telemetry/usage/unload + embedded WebUI |
| `infernix-tools` | `tools_e2e` | Safetensors->v3 convert, inspect/validate, live `bench-gpu` |
