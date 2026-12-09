# Performance Measurements

All benchmarks below were measured directly on release builds (`cargo build --release --workspace --bins`) on this workstation (`NVIDIA GeForce RTX 5060 Ti`, compute capability `sm_120a` / `12.0`, CUDA `12.9`, NVIDIA Driver `620.73.04`).

## Live GPU Kernel & Bandwidth Measurements (`infernix-tools bench-gpu`)

| Workload | Dimensions / Size | Iterations | Avg Latency | Throughput |
|---|---|---|---|---|
| Device-to-Device HBM Copy | `64 MiB` | 20 | `0.3519 ms/iter` (`7.037 ms` total) | `381.47 GB/s` (effective R+W) |
| BF16 `linear` Matmul (`M=1`) | `1x4096 @ 4096x4096^T` | 20 | `0.0314 ms/iter` | `1.0678 TFLOP/s` (`1068.32 GB/s` w/ L2 reuse) |
| BF16 `linear` Matmul (`M=32`) | `32x4096 @ 4096x4096^T` | 20 | `0.6956 ms/iter` | `1.5435 TFLOP/s` (`48.99 GB/s`) |

**Observation**: Single-row decode (`M=1`) achieves high effective L2 bandwidth via the scalar warp reduction kernel (`linear_row.cu`), whereas batched prefill (`M=32`) using the current portable NVRTC scalar/warp kernel is compute-loop bound rather than Tensor Core (`mma.sync` / WMMA) bound and represents the primary optimization opportunity for multi-token prefill.

## Synthetic End-to-End Inference (`target/release/infernix`)

- Model: Synthetic `Qwen3_5ForCausalLM` v3 (2 layers, `hidden=16`, `vocab=32`, 1x GDN + 1x Full Attention, BF16)
- Prompt/Completion: `prompt=17`, `completion=32` (`--greedy`)
- Measured elapsed: **`202.4 ms`** (`158.1 tok/s`)

## Comparison Against Original C++20/CUDA Reference

Direct side-by-side runtime benchmarking against the original C++ reference binary was **not performed** on this system because the original C++ `CMakeLists.txt` requires CUDA 13.4+ (and FP8/TensorCore CUTLASS 13.4 intrinsics), whereas the local toolchain provides CUDA 12.9 (`nvcc V12.9.86`), and no multi-GB real HuggingFace model weights are staged locally.
