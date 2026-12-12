# VERIFICATION_LOG.md

Chronological log of verified builds, hardware tests, real checkpoint runs, and cross-compilation checks on **BEATRICE** (`NVIDIA GeForce RTX 5060 Ti`, `sm_120a` / `12.0`, `16311 MiB` VRAM, NVIDIA Driver `620.73.04`, Fedora 44 x86_64, Rust `1.94.1`).

## 1. Integrated Build, Cross-Compile & Static/Test Gate (Wave 5)
- **Commands Executed:**
  ```bash
  cargo fmt --all -- --check
  cargo clippy --workspace --all-targets -- -D warnings
  cargo build --bins
  cargo build --release --workspace --bins
  cargo check --workspace --all-targets --target x86_64-pc-windows-gnu
  python3 scripts/audit_repo.py --full
  ```
- **Observed Results:**
  - All 6 workspace executables built cleanly in `dev` and `release` profiles (`exit 0`).
  - All 16 workspace crates and apps checked cleanly for `x86_64-pc-windows-gnu` (`exit 0`, 0 errors).
  - `python3 scripts/audit_repo.py --full` exited `0`: **`277` tracked files**, **`70,931` total lines**, max file length **`499` lines** (`<= 500`), `0` forbidden catch-all filenames, `0` `todo!()`/`unimplemented!()`, `cargo fmt --all -- --check` clean, `cargo clippy --workspace --all-targets -- -D warnings` clean.
  - **38 integration suites (+ unit & doc tests):** **101 passed, 0 failed, 0 ignored** (including `hf_packing_and_uses` verifying v3 `uses`, fused-parent `parts`/`range` packing, `ArtifactWeightStore::bind` contiguous BF16 + `QuantizedRowSlice` pointer/offset layout, and RTX 5060 Ti fused `linear_swiglu` vs. unfused GPU equivalence within `< 2e-2` across `bf16`/`fp8`/`q8`/`q4`/`nvfp4`).
  - `<REF>/tools/artifact/inspect.py --json --bindings` validated a Rust-converted v3 artifact cleanly (`version=3 objects=21 bindings=31 uses=19`, `exit 0`).
  - Independent static audit (`audit-reviewer` subagent `c60830b6`): `0` Critical, `0` High, `0` Medium; `2` Low hardening items (overflow checks + BF16 rounding-to-inf guard + bounded expert lookup) fixed before final gate.

## 2. Pure Native Rust HF Checkpoint Conversion & RTX 5060 Ti E2E
- **Checkpoint:** `SoftMaxRD/Qwen3.5-0.8B-Kurdish-Sorani` (`Qwen3_5ForConditionalGeneration`, 24 layers)
- **Converter:** `target/release/infernix-tools convert-safetensors` (100% pure Rust, zero Python `<REF>/tools/convert`)
- **Observed Results:**
  - Converted `515 tensors + 5 resources` (`479` BF16 tensors = `1.59 GiB`, `36` FP32 `a_log`/`dt_bias` tensors = `2.2 KiB`, plus normalized `chat_template.jinja`, `tokenizer.json`, `tokenizer_config.json`, `generation_config.json`, `preprocessor_config.json`).
  - `infernix-tools validate`: `1 shards, 520 objects (1.60 GiB verified bytes)` (`exit 0`).
  - `infernix-serve --plan -`: `"arch": "Qwen3_5ForCausalLM"`, `"fits": true`, `"kv_tokens": 8192` (`exit 0`).
  - `infernix --prompt "Hello" --max-new 16 --greedy`: `, I'm John. I'm going to show you how to use the for` (`prompt=1 completion=16 finish=Length`, `exit 0`).
  - `infernix-perplexity --context 128 --stride 64`: `windows=1 scored_tokens=35 mean_nll=5.005970 perplexity=149.301895 elapsed=174.1 ms` (`exit 0`).
  - `infernix-certify reference` + `verify`: `positions=35 mean_kl=0.00000000 top1_flip_rate=0.000000` (`exit 0`).
  - **Post-Wave 4 Live Runtime (`ForwardScratch` + `linear_add` + all 8 `--kv-dtype` profiles, `--max-new 32 --greedy`)**:
    - `bf16` cold JIT: `4.17 s` (`7.7 tok/s`), warmed `bf16`: `664.5 ms` (`48.2 tok/s`)
    - `fp8` first quant JIT: `2.85 s` (`11.2 tok/s`), `int8`: `360.9 ms` (`88.7 tok/s`), `bf16p`: `363.3 ms` (`88.1 tok/s`), `nvfp4`: `373.8 ms` (`85.6 tok/s`), `k4v2`: `374.5 ms` (`85.4 tok/s`), `k8v4`: `383.0 ms` (`83.5 tok/s`), `vq2`: `386.5 ms` (`82.8 tok/s`).
    - `infernix-perplexity` (`294` scored tokens, `--context 128 --stride 64`): `bf16` `mean_nll=5.156098` (`ppl=173.486111`, `1.59 s`) vs `fp8` `mean_nll=5.152322` (`ppl=172.832342`, `1.37 s`).
  - **Out-of-Tree C++ `<REF>` Build & Interop Check (`858/858` Ninja targets, CUDA `13.4.92`, GCC `16.2.1`)**:
    - Built C++ `infernix`, `infernix-perplexity`, `infernix-certify` (`0` warnings, `0` errors in `13:42.47`).
    - Confirmed `<REF>` requires `Use` edges (`uses: 0` in Rust `convert-safetensors`; all `183` unfused text bindings identical byte-for-byte) and `<REF>/src/ops/weight_input.cpp:172-203` rejects `0.8B` (`H=1024`) while Rust executes it natively.

## 3. Release Benchmarks (`infernix-tools bench-gpu`)
- **D2D HBM Copy (`64 MiB`, `iters=30`):** `10.551–10.592 ms` (`380.16–381.61 GB/s`).
- **BF16 `linear` (`M x 4096 @ 4096 x 4096^T`, `iters=30`):**
  - `M=1`: `0.0285 ms` (`1.1753 TFLOP/s`), `M=8`: `0.0463 ms` (`5.7920 TFLOP/s`), `M=32`: `0.0512 ms` (`20.9811 TFLOP/s`, `13.59x` speedup over scalar warp baseline `1.5435 TFLOP/s`), `M=128`: `0.1709 ms` (`25.1283 TFLOP/s`).
- **Synthetic `Qwen3_5ForCausalLM` Release Inference (`--max-new 32 --greedy`):** greedy `234.4 tok/s` (`136.5 ms`) vs `--spec auto` `381.6 tok/s` (`83.9 ms`, `1.63x` speedup).

## 4. Packaging, Network, & CUDA 13.4.3 Environment Checks
- **Linux Packaging:** `PREFIX=/tmp/infernix_pkg_test ./packaging/linux/install.sh` (`exit 0`, all 6 binaries `--help` checked, cleaned).
- **Live Network & Downloader (`live_download_and_hub` 2/2):** live GitHub Releases API (`latest=windows-2026.12.07`), HF Hub probes (`hf-internal-testing/tiny-random-gpt2` 10 files; `Wallawalla47/Qwen3.5-9B-Infernix` HTTP 404 both unauth/auth), local Axum HTTP `Range` pause/resume + streaming SHA-256 pass & corruption rejection.
- **User-Space CUDA Toolkit `13.4.3`:** Installed to `~/.local/cuda-13.4` (`nvcc release 13.4, V13.4.92`, `7.8G`), verified compiling and running `sm_120a` on `NVIDIA GeForce RTX 5060 Ti` with default GCC `16.2.1` (`DEFAULT_GPP=PASS`).

## 5. `Qwen3.6-27B` NVFP4 Default Model Integration & RTX 5060 Ti E2E
- **Conversion & Validation (`models/Qwen3.6-27B-nvfp4.infernix`):**
  - Retargeted 16 dangling blob symlinks in `models/Qwen3.6-27B/blobs/` to `/home/davidjackson/.cache/huggingface/hub/blobs/`.
  - `./target/release/infernix-tools convert-safetensors --input-dir models/Qwen3.6-27B/snapshots/1cda14dd71a3f47115850eb790f416f165da1cb5 --output models/Qwen3.6-27B-nvfp4.infernix --dtype nvfp4`: `converted 1184 tensors + 6 resources` (`16.44 GiB`, `1 shards`, `1190 objects`, `1296 bindings`).
  - `./target/release/infernix-tools validate models/Qwen3.6-27B-nvfp4.infernix`: `1 shards, 1190 objects (16.44 GiB verified bytes)` (`exit 0`).
- **Default-Model & 16 GiB VRAM Placement Verification:**
  - `./target/release/infernix-serve --plan - --kv-dtype fp8 --max-context 4096 --kv-capacity 4096` (no positional `<model>` arg): `"arch": "Qwen3_5ForCausalLM"`, `"fits": true`, `vram.weights_bytes=14451566340` (`13.46 GiB`, vision skipped, `text/token_embedding` placed on host RAM), `vram.kv_tokens=4096`, `vram.planned_bytes=14756593664`, `ram.planned_bytes=2542796800` (`2.37 GiB`).
  - `./target/release/infernix --prompt "The capital of France is" --max-new 16 --greedy --kv-dtype fp8 --max-context 512 --kv-capacity 512` (no positional `<model>` arg): exited `0`, output `" Paris.\n\n<think>\n\n</think>\n\nThat is correct. **Paris** is the"` (`prompt=5 completion=16 finish=Length elapsed=19.11 s`).
  - Live `./target/release/infernix-launcher --no-browser --port 18234`: auto-seeded `~/.infernix-launcher/infernix-launcher.json` (`default_model: "Qwen3.6-27B"`, `autoload: true`, `load_timeout_s: 600`), reached `"status": "ready"` (`model_name: "Qwen3.6-27B-nvfp4"` in `276.9s`), served `POST /v1/chat/completions` for both explicit `"model": "Qwen3.6-27B"` (`Paris...`) and omitted `"model"` (`4...`), and exited cleanly on `SIGTERM`.
- **Full Gate (`python3 scripts/audit_repo.py --full`, Windows cross-check, `./launch.sh --check-only`):**
  - `python3 scripts/audit_repo.py --full`: exited `0`, **64 test runs, 106 passed, 0 failed, 0 ignored**, all `<= 500` lines (`max = 499`).
  - `cargo check --workspace --all-targets --target x86_64-pc-windows-gnu`: exited `0`.
  - `./launch.sh --check-only`: exited `0`.

## 6. `launch.sh` End-to-End Audit, Fixes & Re-Verification
- **Defects Found & Fixed:**
  1. **Orphaned child processes & stale lockfiles on `SIGTERM`:** `apps/infernix-launcher/src/main.rs` and `apps/infernix-serve/src/main.rs` only handled `ctrl_c()`, ignoring `SIGTERM` sent by `launch_runner.py` (`proc.terminate()`). Added `#[cfg(unix)]` `SIGTERM` + `ctrl_c()` `shutdown_signal()` and joined `autoload_handle` before `shutdown()` in `crates/infernix-launcher-core/src/server.rs`.
  2. **Busy port false-readiness:** `scripts/launch_runner.py` probed HTTP before confirming the bind port was free, so an existing listener on port `1337` or `1234` made `launch.sh` report `READY` for the wrong process. Added pre-spawn `check_port_available(host, port)`.
  3. **IPv6 & `0.0.0.0` / `::` bind/probe bugs:** `BoundLauncherServer::bind` and `BoundHttpServer::bind` concatenated `format!("{host}:{port}")`, and `launch_runner.py` probed raw `::` / `0.0.0.0` / `::1` without bracket formatting or loopback mapping. Switched Rust listeners to tuple `(host, port)` binding and added `format_url_host` / `probe_url_host`.
  4. **Missing browser launch & CORS preflight blocking:** Wired best-effort `maybe_open_browser` in `apps/infernix-launcher/src/main.rs` (skipping headless Linux sessions without `DISPLAY`/`WAYLAND_DISPLAY`) and bypassed auth/model-load on `OPTIONS` preflights in `crates/infernix-launcher-core/src/public_api.rs`.
  5. **Cargo build cache stamp & WebUI staleness:** `scripts/launch_runner.py` previously left `BUILD` uncached when incremental Cargo skipped relinking binaries, and ignored `.html` changes; added `.launch-build.stamp` (`t_before`) + `.html` tracking + `vite.config.ts`/`tsconfig.json`/`package-lock.json` tracking in `scripts/launch_probes.py`, and cleared stale `crates/s` sparklines after `stage_build`.
  6. **Narrow-terminal TUI wrapping, relative paths, & shutdown races:** Made `scripts/launch_tui.py` clamp `box_w` to terminal columns (`56..=96`), resolved caller-CWD relative paths (`--data-dir`, `--serve`, `INFERNIX_DEFAULT_MODEL`) and `--flag=value` deduplication in `scripts/launch_runner.py`, guarded log streaming with a lock + `stop_child()` `SIGKILL` fallback, and hardened `launch.sh` for symlinks and unset `HOME`.
- **Verification Results After Final Edit:**
  - `python3 scripts/audit_repo.py`: exited `0` (**288** tracked files, **74,227** lines, all `<= 500`).
  - `cargo fmt --all -- --check`: exited `0`.
  - `cargo clippy --workspace --all-targets -- -D warnings`: exited `0`.
  - `cargo check --workspace --all-targets --target x86_64-pc-windows-gnu`: exited `0`.
  - `cargo build --release --workspace --bins`: exited `0`.
  - `python3 scripts/test_launch_e2e.py`: **6/6 passed** (`help`, `check_only_cached_and_no_spark_leak`, `pty_narrow_and_wide` 80 & 110 cols, `busy_port_fails_fast`, `hosts_relative_cwd_and_clean_shutdown` for `0.0.0.0`/`::1`/`::`, `missing_serve_model_fails_fast`).
  - `cargo test -p infernix-launcher --test launch_sh_e2e`: **1/1 passed** (live `./launch.sh --serve` + `INFERNIX_DEFAULT_MODEL`, launcher WebUI + CORS `OPTIONS` preflight with API key + child `infernix-serve` GPU inference + `SIGINT` teardown verifying child PID exit and lockfile removal).
  - `(cd apps/infernix-launcher/web && npm run typecheck)` & `./launch.sh --check-only` (x2 cached): exited `0`.
  - Workspace `cargo test`: **102 passed** across `infernix-artifact`, `infernix-certify`, `infernix-core`, `infernix-launcher`, `infernix-launcher-core`, `infernix-media`, `infernix-models` (non-drafter suites), `infernix-ops`, `infernix-product`, `infernix-runtime`, `infernix-serving`, `infernix-text`, and `infernix-tools`; `-p infernix-models --test drafter_gpu` (**0/5**, `ShapeMismatch` host-resident embedding) could not verify on GPU while the user's running `Qwen3.6-27B` `infernix-serve` on port `1337` leaves `< 1 GiB` free VRAM (`VRAM_EMBED_HEADROOM_BYTES`).

## 7. Universal Empirical Autotuner & Full Remediation Verification
- **Scope Implemented & Verified:**
  - `infernix-core::tuning`: **197** live-wired tunable descriptors across all **12** workspace domains, **44** empirical tuner families (`<= 500` lines/file), strict `TunableBounds` + finiteness (`NaN`/`Inf`) validation across all descriptors, atomic sibling temp-file JSON/TOML persistence (`save_profile`), and runtime profile installation (`INFERNIX_TUNING_PROFILE` or `~/.infernix-launcher/tuning.{json,toml}`).
  - Full production wiring across `infernix-core` (NVRTC flags, VMM granularity, Direct I/O, VRAM budget/spill checks), `infernix-ops` (compile-sig-keyed `KernelCache`, shared-memory bounds + parameterized Tensor Core tiles / CUDA block widths / GDN & mixer alignment), `infernix-artifact`, `infernix-text`, `infernix-media`, `infernix-models`, `infernix-runtime` (`Engine::plan` margin, `spill_shortfall`, prefix hold timeouts, scheduler, speculative EWMA, sampling), `infernix-product`, `infernix-serving` (`compact`, `tool_search`, `citations`, `responses_store`), `infernix-launcher-core` (`TUNING_IO_LOCK` + `/launcher/api/tuning*` error propagation), `apps/*`, and `scripts/launch_tuning.py` (`none`, `.json`, `.toml`).
  - `crates/infernix-autotune` (**Tier 6**): empirical GPU/CPU/IO tuners covering all `44` families with numerical/oracle accuracy verification guards (`verified_accurate`), `--model` live prefill sweep, and `infernix-tools autotune` CLI (`list`, `run`, `show`, `verify`, `set`, `reset`).
- **Verification Results After Final Edit (RTX 5060 Ti `sm_120a`):**
  - `cargo fmt --all -- --check`: passed (`exit 0`).
  - `cargo clippy --workspace --all-targets -- -D warnings`: passed (`exit 0`, zero warnings).
  - `cargo check --workspace --all-targets --target x86_64-pc-windows-gnu`: passed (`exit 0`, all 17 workspace members including `infernix-autotune`).
  - `cargo build --release --workspace --bins`: passed (`exit 0`).
  - `python3 scripts/audit_repo.py --full`: passed (`exit 0`, **115 passed, 0 failed, 0 ignored** across **71** workspace test targets, including `tuning_registry`, `ops_tuning_variants`, `tuning_api`, `autotune_gpu_e2e`; **335** code/script/test files, **86,867** total lines, max file `499 <= 500` lines).
  - `python3 scripts/test_launch_e2e.py`: **7/7 passed** (including `launch_tuning_profile_formats` covering `none`, `.json`, and `.toml`).
  - `./target/release/infernix-tools autotune list --json`: returned **197** descriptors (`exit 0`).
  - `./target/release/infernix-tools autotune run --mode standard --output /tmp/infernix_autotune_verify.json` + `./target/release/infernix-tools autotune verify --profile /tmp/infernix_autotune_verify.json`: passed on `NVIDIA GeForce RTX 5060 Ti` with **44/44** finite measurements and all `verified_accurate=True` (notable measured wins: `core.vmm` `6.50x`, `core.direct_io` `1.73x`, `ops.bf16_tc_tile` `2.16x`, `ops.quant_tc_tile` `3.31x`, `ops.sampling` `1.87x`, `ops.kernels` `1.21x`, `models.ablate` `2.84x`, `tools.quantize` `8.64x`, `tools.bench` `4.72x` to `1811.0 GB/s`; temporary verification artifact deleted cleanly).
  - Independent static & functional remediation review (`d5360add-7aaf-446e-82a8-2f4cf0d5a8b1`): **0 Critical**, **0 High**; 3 Medium & 4 Low items reported and immediately resolved prior to final verification run above.

## 8. Nine-Round Single-User Throughput Optimization Campaign (`Qwen3.6-27B-nvfp4.infernix` on `RTX 5060 Ti`)
- **Benchmark Command (`prompt=128`, `conc=1`, `kv=fp8 (cap=256)`, `max_new=64`, `warmup=1`, `iters=2`):**
  ```bash
  INFERNIX_TUNING_PROFILE=none ./target/release/infernix-tools bench-infer models/Qwen3.6-27B-nvfp4.infernix --kv-dtype fp8 --concurrency 1 --prompt-tokens 128 --max-new 64 --warmup 1 --iters 2
  ```
- **Observed Progression (`RTX 5060 Ti`, `sm_120a`):**
  | Stage | Key Optimizations | Load (ms) | TTFT (ms) | Prefill (tok/s) | Decode (tok/s/req) | TPOT (ms/tok) | Agg Out (tok/s) | E2E (tok/s) |
  |---|---|---:|---:|---:|---:|---:|---:|---:|
  | **Baseline** | Pre-optimization | 178934.6 | 46104.36 | 2.8 | 1.26 | 792.30 | 0.67 | 2.0 |
  | **Round 1** | GDN scratch reuse, pinned H2D async, packed SwiGLU (`mlp_dispatch.rs`) | 195502.0 | 6640.69 | 19.3 | 1.26 | 791.84 | 1.13 | 3.4 |
  | **Round 2** | Bit-op `device_math.cuh`, `quant_dot.cuh` vectorized NVFP4/FP8 dot & TC load | 180058.4 | 890.89 | 143.7 | 20.04 | 49.90 | 15.86 | 47.6 |
  | **Round 3** | Register-tiled `dk128` GDN recurrence, fused conv1d/norm (`attn_layer.rs`, `linear_{pair,add}`) | 181108.3 | 694.72 | 184.2 | 21.27 | 47.01 | 17.50 | 52.5 |
  | **Round 4** | Lock-free TLS `active_tuning()`, `TUNING_EPOCH`, `KernelCache` fast path | 204375.6 | 695.27 | 184.1 | 21.30 | 46.95 | 17.52 | 52.6 |
  | **Round 5** | GPU argmax/sampling + 8B async D2H, `O(V)` CPU top-k, prefill head skip, `gpu_exec.rs` | 203850.0 | 692.64 | 184.8 | 22.05 | 45.35 | 18.03 | 54.1 |
  | **Round 6** | Split-K FlashDecoding & `vec8` paged KV attention (`kv_cache_splitk.cuh`, `ops_kv_splitk`) | 196716.3 | 693.14 | 184.7 | 23.10 | 43.29 | 18.71 | 56.1 |
  | **Round 7** | `OnceLock` reader, sequential readahead, double-buffered pinned async loader (`weights_stream.rs`) | 196310.0 | 693.41 | 184.6 | 23.11 | 43.28 | 18.71 | 56.1 |
  | **Round 8** | `BinaryHeap` KV allocator, `UndoMatcher` GBNF + `allowed_first_bytes`, in-place BPE, GPU GDN backup, `lane_pool` | 217601.9 | 683.26 | 187.3 | 23.09 | 43.31 | 18.76 | 56.3 |
  | **Round 9 (`none`)** | Steady-state `T=1` decode CUDA Graph (`qwen3_5_graph.rs`), `QVec128` & 2-row NVFP4 GEMV, MoE expert batching | 163969.9 | 684.91 | 186.9 | 23.75 | 42.11 | 19.17 | 57.5 |
  | **Round 9 (512p, `none`)** | `--prompt-tokens 512`, `kv=fp8 (cap=640)` | 127016.2 | 2611.24 | 196.1 | 23.49 | 42.58 | 12.09 | 108.8 |
  | **Round 9 (Autotuned)** | Quick profile (`/tmp/nvfp4_round9_tuned.json`, 44/44 tuners in 18.1s) + `decision_lanes` clamp | **117832.5** | **497.19** | **257.4** | **23.98** (max 25.21) | **41.81** | **20.48** | **61.4** |
- **Final Workspace Gate After Last Code Edit (`2026-12-12`):**
  - `cargo fmt --all -- --check`: passed (`exit 0`).
  - `python3 scripts/audit_repo.py --full`: passed (`exit 0`, **118 passed, 0 failed, 0 ignored** across **73** test targets including `ops_kv_splitk`, `decode_graph_gpu`, `engine_gpu_e2e`; **348** files, **93,068** lines, max file `500 <= 500` lines).
  - `cargo clippy --workspace --all-targets -- -D warnings`: passed (`exit 0`).
  - `cargo check --workspace --target x86_64-pc-windows-gnu`: passed (`exit 0`, all 17 workspace members).
  - `python3 scripts/test_launch_e2e.py`: **7/7 passed** (`exit 0`).

## 9. Ten-Cycle Autonomous Codebase Optimization Campaign (`OPT-01`..`OPT-10`)
- **Full Audit Trail:** [docs/performance/final_performance_report.md](docs/performance/final_performance_report.md), [optimization_register.md](docs/performance/optimization_register.md), [benchmark_history.json](docs/performance/benchmark_history.json), [benchmark_history.md](docs/performance/benchmark_history.md), [optimization_journal.md](docs/performance/optimization_journal.md).
- **Verified Cycle Highlights (`RTX 5060 Ti` `sm_120a` & `Ryzen 9 5900X`):**
  - **C0 (`BM-000`):** Fixed CUDA stream sync / warp race (`memory.rs`, `kv_cache_quant.cu`); built `bench-kernels`.
  - **C1–C2 (`OPT-01..02`):** PTX `cvt.rn.bf16x2.f32`, dual-acc ILP, 2-stage double-buffered register-blocked NVFP4 TC GEMM (`16.04 TFLOP/s` final vs `9.09` C0, **`+76.4%`**).
  - **C3–C4 (`OPT-03..04`):** `linear_add_nvfp4_2row_kernel` (`+7.7%`), 2-stage BF16 TC GEMM (`8.69 TFLOP/s` final vs `6.95` C0, **`+25.0%`**), `linear_bf16_gemv_m1_2row_kernel` (`+20.0%` @ 84% contention). Reverted 2 regressed NVFP4 attempts (`BM-003-ATTEMPT-1/-2`).
  - **C5 (`OPT-05`):** 1-warp `__syncwarp()` GDN `dk128` (`0.1385` vs `0.1595 ms`, **`+15.2%`**); reverted 2 spill/reg attempts (`BM-005-ATTEMPT-1/-2`).
  - **C6–C7 (`OPT-06..07`):** Histogram + smem-compacted `sample_logits_f32_kernel` (**`22.8x`** uncontended `5.1937 -> 0.2274 ms`); zero-smem `u32` `__shfl_sync` FP8/INT8 KV attention (`0.0419 ms` vs `0.0523`, **`+24.8%`**, `racecheck` `0 errors`).
  - **C8–C9 (`OPT-08..09`):** Bit-exact IEEE-754 `f32_to_e4m3fn_u8` & branchless `e2m1` (`3.92x` 1T / `2.36x` MT `tools.quantize`); streaming zero-alloc `tool_search_bm25.rs` (`4.61x` `serving.tools`), `prefix_cache` (`+43.3%`), `citations` (`+24.0%`).
  - **C10 (`OPT-10`):** Audited `M=1..32` BF16 crossover; vectorized 5 BF16 elementwise kernels with `EV128` (`swiglu_128x17408` **`2.11x`** `0.0291->0.0138 ms`, `res_add_128x5120` **`2.00x`** `0.0046->0.0023 ms`).
  - **End-to-End 27B (`BM-010-E2E-128` vs `BM-000-E2E-128`, `none` profile):** TTFT **`720.37 -> 458.59 ms` (`-36.3%`, `1.57x` faster)**, Prefill **`177.69 -> 279.12 tok/s` (`+57.1%`)**, Decode `22.65 tok/s` (bounded by `2,679 MiB` PCIe spill), E2E **`54.32 -> 59.25 tok/s` (`+9.1%`)**.
- **Final Clean Validation Gate (`OPT-10` Complete):**
  - `cargo fmt --all -- --check`: passed (`exit 0`).
  - `cargo clippy --workspace --all-targets -- -D warnings`: passed (`exit 0`, zero warnings).
  - `cargo build --release --workspace --bins`: passed (`exit 0`).
  - `cargo check --workspace --target x86_64-pc-windows-gnu`: passed (`exit 0`).
  - `python3 scripts/audit_repo.py --full`: passed (`exit 0`, **`119 passed, 0 failed, 0 ignored`** across **`73`** workspace test/doc-test runs, all tracked files `<= 500` lines).
  - `python3 scripts/test_launch_e2e.py`: **`7/7 passed`** (`exit 0`).
  - `python3 -m json.tool docs/performance/benchmark_history.json > /dev/null`: passed (`exit 0`).
