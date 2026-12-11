# PROJECT_STATUS.md

- **Current Phase:** `launch.sh` End-to-End Hardening & Verification Complete
- **Current Task:** `launch.sh` / `infernix-launcher` / `infernix-serve` Lifecycle, Networking, Build Caching, and TUI Fixes Verified
- **Last Verified Milestone:** `python3 scripts/audit_repo.py`, `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo check --workspace --all-targets --target x86_64-pc-windows-gnu`, `cargo build --release --workspace --bins`, `python3 scripts/test_launch_e2e.py` (**6/6** scenarios passed), `cargo test -p infernix-launcher --test launch_sh_e2e` (**1/1** full-stack GPU E2E passed), `(cd apps/infernix-launcher/web && npm run typecheck)`, and `./launch.sh --check-only` (x2 cached). Across the full workspace test suite, **102 tests passed** (`infernix-artifact`, `infernix-certify`, `infernix-core`, `infernix-launcher`, `infernix-launcher-core`, `infernix-media`, `infernix-models` non-drafter tests, `infernix-ops`, `infernix-product`, `infernix-runtime`, `infernix-serving`, `infernix-text`, `infernix-tools`), while `-p infernix-models --test drafter_gpu` (**5/5 failed**) could not verify on GPU while the user's running `Qwen3.6-27B` `infernix-serve` on port `1337` leaves `< 1 GiB` free VRAM (`VRAM_EMBED_HEADROOM_BYTES` forces host-resident `text/token_embedding`).
- **Remaining Tasks:**
  - Execute side-by-side C++20/CUDA reference timing & KLD comparison on `Qwen3.6-27B` (`H=5120`) if desired
  - Verify MoE-offloaded, `Qwen4`, `Inkling2`, and companion neural drafter HF checkpoints when available
  - Execute release test & runtime smoke suite on a physical Windows GPU host (`x86_64-pc-windows-gnu` cross-compile check already passes)
- **Blocking Issues:**
  - **External / Hardware Scope Only:** No Linux x86_64 RTX 5060 Ti code blockers remain. Windows runtime execution is unavailable on this Linux-only host, and MoE/`Qwen4`/`Inkling2`/drafter multi-GB checkpoints are not staged locally.
- **Most Recent Successful Build:**
  - Debug: `cargo build --workspace --bins` (exit `0`, 6 executables)
  - Release: `cargo build --release --workspace --bins` (exit `0`, 6 executables)
  - Windows target check: `cargo check --workspace --all-targets --target x86_64-pc-windows-gnu` (exit `0`, all 16 workspace members)
- **Most Recent Successful Test Run:**
  - `python3 scripts/test_launch_e2e.py` (**6/6** passed) + `cargo test -p infernix-launcher --test launch_sh_e2e` (**1/1** passed) + `cargo test -p infernix-launcher -p infernix-launcher-core -p infernix-product -p infernix-serving -p infernix-runtime` (**24/24** passed) + all other non-drafter crates passed (**102 passed** total across workspace); `-p infernix-models --test drafter_gpu` (**0/5**, blocked by `< 1 GiB` free VRAM while user's port-1337 server is running); **`288`** tracked files, **`74,227`** lines, max file **`499`** lines (`<= 500`)
  - Pure native Rust HF checkpoint conversion & E2E runs on `Qwen/Qwen3.6-27B` (`models/Qwen3.6-27B-nvfp4.infernix`, `16.44 GiB` NVFP4 v3) and `SoftMaxRD/Qwen3.5-0.8B-Kurdish-Sorani` (`1.60 GiB` BF16 v3): exit `0`
