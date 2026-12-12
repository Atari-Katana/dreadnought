# PROJECT_STATUS.md

- **Current Phase:** 10-Cycle Autonomous Performance Optimization & Refinement Campaign Complete (`OPT-01`..`OPT-10` on `RTX 5060 Ti` `sm_120a` + `Ryzen 9 5900X`)
- **Current Task:** Completed all **10** performance optimization cycles with full audit trail ([docs/performance/final_performance_report.md](docs/performance/final_performance_report.md)), covering Tensor Core BF16/NVFP4 double buffering & register blocking, 2-row NVFP4/BF16 GEMV, 1-warp GDN `__syncwarp()`, `18.1x–22.8x` histogram+smem top-k/top-p sampler, register-shuffled `u32` FP8/INT8 KV attention, bit-exact IEEE-754 CPU quantization, zero-alloc streaming BM25 tool search, and 128-bit `EV128` BF16 elementwise vectorization.
- **Last Verified Milestone:** `BM-010-E2E-128` live `Qwen3.6-27B-nvfp4` (`INFERNIX_TUNING_PROFILE=none`, `14,891 MiB` free VRAM): **TTFT `720.37 -> 458.59 ms` (`-36.3%`, `1.57x` faster), Prefill `177.69 -> 279.12 tok/s` (`+57.1%`), Decode `22.65 tok/s`, E2E `54.32 -> 59.25 tok/s` (`+9.1%`)**; GPU microkernels (`nvfp4_tc 16.04 TFLOP/s` `+76.4%`, `bf16_tc 8.69 TFLOP/s` `+25.0%`, `kv_fp8_splitk 0.0419 ms` `+24.8%`, `sample_v248k 0.2274 ms` `22.8x`, `swiglu_128x17408 0.0138 ms` `2.11x`, `res_add_128x5120 0.0023 ms` `2.00x`); CPU subsystems (`serving.tools` `4.61x`, `tools.quantize` `3.92x` 1T / `2.33x–2.36x` MT, `runtime.prefix_cache` `+43.3%`, `serving.citations` `+24.0%`). Pending final workspace gate verification & push to `origin/main`.
- **Remaining Tasks:**
  - Complete final workspace clean gate (`fmt`, `clippy`, `release`, `x86_64-pc-windows-gnu`, `audit_repo.py --full`, `test_launch_e2e.py`) and push verified commit to `origin/main`
  - Execute side-by-side C++20/CUDA reference timing & KLD comparison on `Qwen3.6-27B` (`H=5120`) if desired
  - Verify MoE-offloaded, `Qwen4`, `Inkling2`, and companion neural drafter HF checkpoints when available
  - Execute release test & runtime smoke suite on a physical Windows GPU host (`x86_64-pc-windows-gnu` cross-compile check passes)
- **Blocking Issues:**
  - **External / Hardware Scope Only:** No Linux x86_64 RTX 5060 Ti code blockers remain; 27B weights (`16,825.5 MiB`) spill `2,679 MiB` over PCIe on 16 GiB VRAM (`14,891 MiB` free), bounding `M=1` decode TPOT at `44.16 ms/tok`. Windows runtime execution and unstaged multi-GB checkpoints remain external.
- **Most Recent Successful Build:**
  - Release: `cargo build --release --workspace --bins` (exit `0` post Cycle 10)
  - Windows target check: `cargo check --workspace --target x86_64-pc-windows-gnu` (exit `0` post Cycle 10)
- **Most Recent Successful Test Run:**
  - Full final workspace validation gate: `cargo fmt --all -- --check` (exit `0`), `cargo clippy --workspace --all-targets -- -D warnings` (exit `0`), `python3 scripts/audit_repo.py --full` (**119 passed, 0 failed, 0 ignored** across **73** test runs, max file `<= 500` lines), `python3 scripts/test_launch_e2e.py` (**7/7** passed), and `benchmark_history.json` JSON validation (exit `0`).
  - Live `models/Qwen3.6-27B-nvfp4.infernix` `BM-010-E2E-128` (`conc=1`, `prompt=128`, `max_new=64`, `kv=fp8`, `none`): `458.59 ms` TTFT, `279.12 tok/s` prefill, `22.65 tok/s` decode, `59.25 tok/s` E2E (`exit 0`).
