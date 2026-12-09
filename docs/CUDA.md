# CUDA Execution & Kernel Architecture

## Driver & NVRTC Runtime Design

`crates/infernix-core` dynamically loads the NVIDIA CUDA Driver API (`libcuda.so.1`) and NVRTC compiler (`libnvrtc.so`) via `libloading` without compile-time CUDA SDK linking conflicts:

- **Device Discovery & Contexts** (`src/cuda/device.rs`): enumerates GPUs, inspects compute capability (`cc_major`, `cc_minor`), SM count, warp size, and free/total VRAM (`cuMemGetInfo_v2`).
- **Streams, Events & Graphs** (`src/cuda/stream.rs`, `graph.rs`): non-blocking streams, timing events (`cuEventElapsedTime`), CUDA graph capture/instantiate/launch (`cuStreamBeginCapture` / `cuGraphLaunch`).
- **Memory Management** (`src/cuda/memory.rs`, `pool.rs`): RAII `DeviceBuffer`, page-locked `PinnedBuffer`, `GpuArena` bump/reuse pools.

## NVRTC Kernel Suite (`crates/infernix-ops/kernels/`)

17 `.cu` kernel modules compiled at runtime against the active GPU architecture (including Blackwell `sm_120a` and Ada/Hopper architectures; verified on RTX 5060 Ti `sm=12.0` under CUDA 12.9 driver 620.73.04):

- **Linear & Quantized GEMM**: `linear_row.cu`, `linear_block.cu` (BF16, Q2–Q8 `RowSplit`, `Fp8Row`, `Fp8G32E8M0`, `Nvfp4`/`Nvfp4Mul`)
- **Attention & KV Cache**: `attention_decode.cu`, `attention_prefill.cu`, `kv_store.cu` (BF16, INT8 group64, FP8 e4m3 row256, NVFP4, K8V4, VQ2, K4V2, BF16-packed)
- **Recurrent Gated DeltaNet**: `gdn.cu`
- **Normalization & Position**: `rmsnorm.cu`, `rope.cu`
- **Elementwise & Mixing**: `elementwise.cu`, `stream_mix.cu`
- **MoE & Adapters**: `moe.cu`, `adapters.cu` (PEFT LoRA + `ablate-direction-v3`)
- **Sampling**: `sampling.cu`

## CUDA 12.9 vs Reference CUDA 13.4 Note

The original C++ repository targets CUDA 13.4 (`CMakeLists.txt`). This Rust reimplementation compiles kernels through NVRTC using header-free standard CUDA C builtins and driver APIs compatible with CUDA 12.9+ as well as 13.4+.
