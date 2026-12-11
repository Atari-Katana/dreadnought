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
