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
