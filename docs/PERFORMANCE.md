# Performance Measurements

All benchmarks below were measured directly on release builds (`cargo build --release --workspace --bins`) on this workstation (`NVIDIA GeForce RTX 5060 Ti`, compute capability `sm_120a` / `12.0`, `16311 MiB` VRAM, CUDA `12.9` / `nvcc V12.9.86`, NVIDIA Driver `620.73.04`, host `GNU 16.2.1`, CMake `4.3.0`).

## Live GPU Kernel & Bandwidth Measurements (`infernix-tools bench-gpu`)

### Device-to-Device HBM Bandwidth (`64 MiB`, `iters=30`)

- Measured across 6 sweeps (`M = 1, 8, 16, 32, 64, 128`): `10.551–10.592 ms` total (`380.16–381.61 GB/s` effective R+W bandwidth).

### BF16 `linear` Matmul (`M x 4096 @ 4096 x 4096^T`, `iters=30`)

`infernix_ops::linear` (`crates/infernix-ops/src/linear.rs`) dispatches `linear_bf16_kernel` (`linear_row.cu`) for `M < 8` and the PTX Tensor Core `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` kernel `linear_bf16_tiled_kernel` (`linear_tiled.cu`, `BM=32, BN=64, BK=64`) for `M >= 8` on `sm_80+`.

| `M` | Kernel Dispatched | Avg Latency | Effective Compute | Effective Bandwidth |
|---|---|---|---|---|
| `1` | `linear_bf16_kernel` (`linear_row.cu`) | `0.0285 ms/iter` | `1.1753 TFLOP/s` | `1175.89 GB/s` (w/ L2 reuse) |
| `8` | `linear_bf16_tiled_kernel` (`linear_tiled.cu`) | `0.0463 ms/iter` | `5.7920 TFLOP/s` | `726.83 GB/s` |
| `16` | `linear_bf16_tiled_kernel` (`linear_tiled.cu`) | `0.0481 ms/iter` | `11.1605 TFLOP/s` | `702.98 GB/s` |
| `32` | `linear_bf16_tiled_kernel` (`linear_tiled.cu`) | `0.0512 ms/iter` | `20.9811 TFLOP/s` | `665.91 GB/s` |
| `64` | `linear_bf16_tiled_kernel` (`linear_tiled.cu`) | `0.0884 ms/iter` | `24.2834 TFLOP/s` | `391.29 GB/s` |
| `128` | `linear_bf16_tiled_kernel` (`linear_tiled.cu`) | `0.1709 ms/iter` | `25.1283 TFLOP/s` | `208.58 GB/s` |

**Comparison vs. Pre-Tiled Baseline (Milestone 8)**:
- At `M=32` (`32x4096 @ 4096x4096^T`), throughput improved from **`1.5435 TFLOP/s`** (`0.6956 ms/iter`, `48.99 GB/s`) with the scalar warp kernel to **`20.9811 TFLOP/s`** (`0.0512 ms/iter`, `665.91 GB/s`) with `linear_bf16_tiled_kernel` — a **`13.59x`** speedup.
- `M=128` reaches **`25.1283 TFLOP/s`** (`0.1709 ms/iter`), confirming compute-bound Tensor Core scaling on `sm_120a`.

## Synthetic End-to-End Inference (`target/release/infernix`)

- Model: Synthetic `Qwen3_5ForCausalLM` v3 (2 layers: 1x `linear_attention` GDN + 1x `full_attention`, `hidden_size=16`, `vocab_size=32`, BF16)
- Prompt/Options: `--prompt "benchmark" --max-new 32 --greedy --max-context 256 --kv-capacity 256` (`prompt=9`, `cached=0`, `completion=32`, `finish=Length`)
- Greedy baseline: **`136.5 ms`** (**`234.4 tok/s`**)
- With `--spec auto` (lossless N-gram suffix speculative decoding; identical 32 output token IDs): **`83.9 ms`** (**`381.6 tok/s`**, **`1.63x`** speedup)

## Original C++20/CUDA Reference Baseline Status

Direct side-by-side runtime benchmarking against the original C++20/CUDA reference repository was **not performed** on this workstation because out-of-tree CMake configuration (`cmake -S <REF> -B /tmp/ref_cmake_probe -G Ninja`) fails under the local toolchain, and all reference benchmarks in `bench/cmake/InfernixBenchmarks.cmake` link against the main `infernix_ops` target:

1. **Host compiler mismatch (`GNU 16.2.1` vs `nvcc 12.9`)**: CMake fails at `CMakeLists.txt:15 (project)` during `CMakeDetermineCompilerId` with `host_config.h:143:2: error: #error -- unsupported GNU version! gcc versions later than 14 are not supported!`. Passing `-DCMAKE_CUDA_FLAGS="-allow-unsupported-compiler"` still fails during compiler ID with 100 errors in `/usr/include/c++/16/type_traits`.
2. **Minimum CUDA toolkit gate (`13.4+` vs `12.9`)**: `CMakeLists.txt:21-27` explicitly rejects `CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 13.4` with `FATAL_ERROR` because pre-13.4 toolkits do not support the reference's `sm_120a` CUTLASS/CUDA 13.4 kernels safely.
3. **Multi-GB weights**: Pure native Rust `convert-safetensors` + real `0.8B` (`1.60 GiB` converted) `Qwen3.5` checkpoint inference was verified end-to-end on RTX 5060 Ti, but no multi-GB `9B+` HuggingFace `.infernix` checkpoint is staged locally (and user-space CUDA `13.4.3` at `~/.local/cuda-13.4` was installed after the pre-install CMake probe below).
