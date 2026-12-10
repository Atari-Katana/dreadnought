# Known Limitations & Honest Engineering Disclosure

The workspace compiles natively on Linux (`dev` and `release`) and passes cross-compilation checks on Windows GNU (`cargo check --workspace --all-targets --target x86_64-pc-windows-gnu`, `exit 0`), passes **36 test suites (98 passed, 0 failed)** on `NVIDIA GeForce RTX 5060 Ti`, and contains zero placeholder implementations. The remaining scope items are external verification gates or upstream design boundaries:

1. **Multi-GB & Unstaged Checkpoints**:
   - Pure native Rust HF -> `.infernix` v3 conversion (`infernix-tools convert-safetensors`, zero Python `<REF>/tools/convert`) and end-to-end RTX 5060 Ti GPU execution were verified on `SoftMaxRD/Qwen3.5-0.8B-Kurdish-Sorani` (`1.60 GiB` converted v3 artifact, `515` tensors + `5` resources, `infernix-serve --plan`, `infernix` greedy CLI, `infernix-perplexity`, and `infernix-certify` `mean_kl=0.00000000`).
   - Multi-billion-parameter (`9B+`) checkpoints, host/SSD-offloaded MoE banks, `Qwen4`/`Inkling2` real checkpoints, and companion neural drafter weights remain untested locally (`Wallawalla47/Qwen3.5-9B-Infernix` returned HTTP `404 Not Found` on HF Hub).
2. **Speculative Neural Drafter Architecture Boundaries**:
   - `Mtp` (Qwen3.5), `DFlash2`, `DSpark`, and `DSpine` GPU drafters, target hidden-tap extraction, and end-to-end GDN/KV/drafter snapshot rollback are wired into `Engine` and verified against FP64 oracles (`drafter_gpu` 5/5 passing).
   - Vanilla `SpeculativeBackend::DFlash` and `Qwen4` `Mtp` explicitly return `ModelError::UnsupportedArchitecture`.
3. **Windows Host Execution**:
   - Full `#[cfg(windows)]` backends are implemented (`direct_io_win.rs`, Win32 `GlobalMemoryStatusEx`/`K32GetProcessMemoryInfo`, `GetSystemTimes`, `OpenProcess`/`GetExitCodeProcess`/`TerminateProcess`, `.exe` sibling lookup, drive enumeration, `render_launch_script_ps1`, `pdfium.dll`) and pass `cargo check --workspace --all-targets --target x86_64-pc-windows-gnu` + Windows `-D warnings` Clippy cleanly. Physical Windows GPU runtime execution was not run on this Linux workstation.
4. **C++20/CUDA Baseline & External `llama-perplexity` Cross-Binary Gap**:
   - User-space CUDA Toolkit `13.4.3` (`V13.4.92`) was installed at `~/.local/cuda-13.4` and verified on RTX 5060 Ti with default GCC `16.2.1` (`DEFAULT_GPP=PASS`), unblocking `<REF>` CMake configuration, but full C++ vs. Rust side-by-side timing and KLD comparison has not yet been executed.
5. **Architectural Scope Boundaries**:
   - Tool calls are returned to the client for external execution; launcher ablation training invokes external PyTorch `ablate.py`; `infernix-certify --threads N` parses/validates thread counts while host KLD scoring executes single-threaded.
