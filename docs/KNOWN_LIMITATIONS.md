# Known Limitations & Honest Engineering Disclosure

The workspace compiles natively on Linux (`dev` and `release`) and passes cross-compilation checks on Windows GNU (`cargo check --workspace --all-targets --target x86_64-pc-windows-gnu`, `exit 0`), passes **37 integration suites (+ unit tests; 100 passed, 0 failed, 0 ignored)** on `NVIDIA GeForce RTX 5060 Ti`, and contains zero placeholder implementations. The remaining scope items are external verification gates or upstream design boundaries:

1. **Multi-GB & Unstaged Checkpoints**:
   - Pure native Rust HF -> `.infernix` v3 conversion (`infernix-tools convert-safetensors`, zero Python `<REF>/tools/convert`) and end-to-end RTX 5060 Ti GPU execution were verified on `SoftMaxRD/Qwen3.5-0.8B-Kurdish-Sorani` (`1.60 GiB` converted v3 artifact, `515` tensors + `5` resources, `infernix-serve --plan`, `infernix` greedy CLI, `infernix-perplexity`, and `infernix-certify` `mean_kl=0.00000000`).
   - Multi-billion-parameter (`9B+`) checkpoints, host/SSD-offloaded MoE banks, `Qwen4`/`Inkling2` real checkpoints, and companion neural drafter weights remain untested locally (`Wallawalla47/Qwen3.5-9B-Infernix` returned HTTP `404 Not Found` on HF Hub).
2. **Speculative Neural Drafter Architecture Boundaries**:
   - `Mtp` (Qwen3.5), `DFlash2`, `DSpark`, and `DSpine` GPU drafters, target hidden-tap extraction, and end-to-end GDN/KV/drafter snapshot rollback are wired into `Engine` and verified against FP64 oracles (`drafter_gpu` 5/5 passing).
   - Vanilla `SpeculativeBackend::DFlash` and `Qwen4` `Mtp` explicitly return `ModelError::UnsupportedArchitecture`.
3. **Windows Host Execution**:
   - Full `#[cfg(windows)]` backends are implemented (`direct_io_win.rs`, Win32 `GlobalMemoryStatusEx`/`K32GetProcessMemoryInfo`, `GetSystemTimes`, `OpenProcess`/`GetExitCodeProcess`/`TerminateProcess`, `.exe` sibling lookup, drive enumeration, `render_launch_script_ps1`, `pdfium.dll`) and pass `cargo check --workspace --all-targets --target x86_64-pc-windows-gnu` + Windows `-D warnings` Clippy cleanly. Physical Windows GPU runtime execution was not run on this Linux workstation.
4. **C++20/CUDA Baseline & Artifact Schema Parity Notes**:
   - Out-of-tree C++ `<REF>` (`infernix`, `infernix-perplexity`, `infernix-certify`, `858/858` Ninja steps, `0` warnings) compiled cleanly with user-space CUDA `13.4.3` (`V13.4.92`) and GCC `16.2.1`.
   - Testing C++ against `SoftMaxRD/Qwen3.5-0.8B` established that: (a) `<REF>`'s C++ `weight_input.cpp:172-203` only supports `H=5120` (27B), `2048` (35B-A3B), and `3072` (122B-A10B), aborting on `H=1024` (`0.8B`) with `unsupported logical projection geometry` while Rust runs `0.8B` natively across all 8 `--kv-dtype` modes (`48.2–88.7 tok/s`); and (b) `<REF>` requires `Use` directory records and fused parent tensors that Rust `convert-safetensors` currently omits (`uses: 0`, all `183` unfused text bindings identical byte-for-byte). Side-by-side `27B`/`35B-A3B` timing/KLD awaits multi-GB weights.
5. **Architectural Scope Boundaries**:
   - Tool calls are returned to the client for external execution; launcher ablation training invokes external PyTorch `ablate.py`; `infernix-certify --threads N` parses/validates thread counts while host KLD scoring executes single-threaded.
