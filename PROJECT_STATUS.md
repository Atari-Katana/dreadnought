# PROJECT_STATUS.md

- **Current Phase:** Post-Wave 3 Complete Code Parity, Cross-OS Portability, & Hardware Verification
- **Current Task:** Wave C Audit & Final Repository Release Commit (`AGENTS.md` §11 sync)
- **Last Verified Milestone:** Wave D final audit fixes & verification gate (`cargo build --bins`, `cargo build --release --workspace --bins`, `cargo check --workspace --all-targets --target x86_64-pc-windows-gnu`, `python3 scripts/audit_repo.py --full`) — **36 test suites**, **98 passed, 0 failed, 0 ignored**, exit `0`
- **Remaining Tasks:**
  - Execute side-by-side C++20/CUDA reference benchmark & KLD comparison now that CUDA Toolkit `13.4.3` is installed at `~/.local/cuda-13.4` (`-ccbin`/GCC 16 compat check for `<REF>`)
  - Verify multi-GB (`9B+`), MoE-offloaded, `Qwen4`, `Inkling2`, and companion neural drafter HF checkpoints when available
  - Execute release test & runtime smoke suite on a physical Windows GPU host (`x86_64-pc-windows-gnu` cross-compile check already passes)
- **Blocking Issues:**
  - **External / Hardware Scope Only:** No Linux x86_64 RTX 5060 Ti code blockers remain. Windows runtime execution is unavailable on this Linux-only host, and multi-GB/gated checkpoints (`Wallawalla47/Qwen3.5-9B-Infernix` returned HTTP `404 Not Found`) are not staged locally.
- **Most Recent Successful Build:**
  - Debug: `cargo build --bins` (exit `0`, 6 executables)
  - Release: `cargo build --release --workspace --bins` (exit `0`, 6 executables)
  - Windows target check: `cargo check --workspace --all-targets --target x86_64-pc-windows-gnu` (exit `0`, all 16 workspace members)
- **Most Recent Successful Test Run:**
  - `python3 scripts/audit_repo.py --full` on `NVIDIA GeForce RTX 5060 Ti` (`sm_120a`): **36 test suites, 98 passed, 0 failed, 0 ignored**, exit `0`
  - Pure native Rust HF checkpoint conversion & E2E run on `SoftMaxRD/Qwen3.5-0.8B-Kurdish-Sorani` (`infernix-tools convert-safetensors` -> `infernix`, `infernix-serve --plan`, `infernix-perplexity`, `infernix-certify`): exit `0`, `mean_kl=0.00000000`
