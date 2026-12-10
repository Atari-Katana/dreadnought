# PROJECT_STATUS.md

- **Current Phase:** Wave 4 Complete (Live Runtime Wiring, C++ CUDA 13.4 Out-of-Tree Build & Interop Check, Audit Fixes)
- **Current Task:** Wave 4 Final Repository Verification & Commit
- **Last Verified Milestone:** Wave 4 final verification gate (`cargo build --bins`, `cargo build --release --workspace --bins`, `cargo check --workspace --all-targets --target x86_64-pc-windows-gnu`, `python3 scripts/audit_repo.py --full`) — **37 integration suites (+ unit tests), 100 passed, 0 failed, 0 ignored**, exit `0`; plus live quantized KV + reusable `ForwardScratch` release benchmarks (`SoftMaxRD/Qwen3.5-0.8B` `48.2–88.7 tok/s` across all 8 `--kv-dtype` modes) & out-of-tree C++ `<REF>` CUDA `13.4.3` build (`858/858` Ninja targets)
- **Remaining Tasks:**
  - Execute side-by-side C++20/CUDA reference timing & KLD comparison on a `<REF>`-supported geometry (`H=2048/5120`) and add optional `Use`/fused parent emission in `convert-safetensors` when multi-GB checkpoints are staged
  - Verify multi-GB (`9B+`), MoE-offloaded, `Qwen4`, `Inkling2`, and companion neural drafter HF checkpoints when available
  - Execute release test & runtime smoke suite on a physical Windows GPU host (`x86_64-pc-windows-gnu` cross-compile check already passes)
- **Blocking Issues:**
  - **External / Hardware Scope Only:** No Linux x86_64 RTX 5060 Ti code blockers remain. Windows runtime execution is unavailable on this Linux-only host, and multi-GB/gated checkpoints (`Wallawalla47/Qwen3.5-9B-Infernix` returned HTTP `404 Not Found`) are not staged locally.
- **Most Recent Successful Build:**
  - Debug: `cargo build --bins` (exit `0`, 6 executables)
  - Release: `cargo build --release --workspace --bins` (exit `0`, 6 executables)
  - Windows target check: `cargo check --workspace --all-targets --target x86_64-pc-windows-gnu` (exit `0`, all 16 workspace members)
- **Most Recent Successful Test Run:**
  - `python3 scripts/audit_repo.py --full` on `NVIDIA GeForce RTX 5060 Ti` (`sm_120a`): **37 integration suites (+ unit tests), 100 passed, 0 failed, 0 ignored**, exit `0`; **`274`** tracked files, **`69,738`** lines, max file **`490`** lines (`<= 500`)
  - Pure native Rust HF checkpoint conversion & E2E run on `SoftMaxRD/Qwen3.5-0.8B-Kurdish-Sorani` (`infernix-tools convert-safetensors` -> `infernix`, `infernix-serve --plan`, `infernix-perplexity`, `infernix-certify`): exit `0`, `mean_kl=0.00000000`
