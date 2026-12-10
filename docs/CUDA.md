# CUDA Execution & Kernel Architecture

## Driver & NVRTC Runtime Design

`crates/infernix-core` dynamically loads the NVIDIA CUDA Driver API (`libcuda.so.1`) and NVRTC compiler (`libnvrtc.so`) via `libloading` without compile-time CUDA SDK linking conflicts:

- **Device Discovery & Contexts** (`src/cuda/device.rs`): enumerates GPUs, inspects compute capability (`cc_major`, `cc_minor`), SM count, warp size, and free/total VRAM (`cuMemGetInfo_v2`).
- **Streams, Events & Graphs** (`src/cuda/stream.rs`, `graph.rs`): non-blocking streams, timing events (`cuEventElapsedTime`), CUDA graph capture/instantiate/launch (`cuStreamBeginCapture` / `cuGraphLaunch`).
- **Memory Management** (`src/cuda/memory.rs`, `pool.rs`): RAII `DeviceBuffer`, page-locked `PinnedBuffer`, `GpuArena` bump/reuse pools.

## NVRTC Kernel Suite (`crates/infernix-ops/kernels/`)

11 `.cu` kernel modules plus shared `device_math.cuh` compiled at runtime against the active GPU architecture (including Blackwell `sm_120a` and Ada/Hopper architectures; verified on RTX 5060 Ti `sm=12.0` under CUDA 12.9 driver 620.73.04):

- **Shared Device Math Header**: `device_math.cuh`
- **Tiled Tensor Core BF16 GEMM**: `linear_tiled.cu` (`linear_bf16_tiled_kernel`) — shared-memory tiled (`BM=32`, `BN=64`, `BK=64`, 128 threads / 2x2 warp grid, bank-conflict-free stride `72`) using inline PTX `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`. Automatically dispatched by `infernix_ops::linear::linear` for contiguous `Bf16` when `cc_major >= 8`, `m_rows >= 8`, and `m_u32.div_ceil(32) <= u16::MAX`. On RTX 5060 Ti (`M=32, N=4096, K=4096`), `ops_linear_tiled` measures `50.82 us` (`21.13 TFLOPS`) vs `686.09 us` (`1.57 TFLOPS`) for `linear_row.cu` (`13.50x` speedup).
- **Row & Block Linear / Quantized GEMM**: `linear_row.cu`, `linear_block.cu` (`M < 8` BF16 fallback, Q2–Q8 `RowSplit`, `Fp8Row`, `Fp8G32E8M0` MXFP8, `Nvfp4`/`Nvfp4Mul`, `Rg16` NVFP4).
- **Attention & KV Cache**: `attention_kv.cu` (flash prefill & paged decode across all 8 KV formats: BF16, INT8 group64, FP8 e4m3 row256, NVFP4, K8V4, VQ2, K4V2, BF16-packed).
- **Recurrent Gated DeltaNet**: `linear_attention.cu` (`causal_conv1d_silu_bf16`, `gdn_gating_f32`, `gated_delta_rule_f32`).
- **Normalization & Position**: `norm_rope.cu` (RMSNorm with offset/residual/QKV/RoPE epilogues, LayerNorm, L2Norm, 1D RoPE & 3D MRoPE).
- **Elementwise & Mixing**: `elementwise.cu`, `stream_mix.cu` (`block_residual_mix_bf16`, `broadcast_streams_bf16`, `gated_blend_bf16`).
- **MoE & Adapters**: `moe.cu`, `adapters.cu` (PEFT LoRA + `ablate-direction-v3` + `tanh_softcap`).
- **Sampling**: `sampling.cu` (`apply_token_mask_f32`, `argmax_f32`, `sample_logits_f32`).

Additionally, `crates/infernix-models/src/drafter_kernels.rs` embeds `drafter_kernels.cu` compiled through NVRTC `KernelCache` for neural drafter execution (`dflash_conv_op_bf16`, `dflash_selector_step_f32`, `dspark_fill_mask_bf16`, `dspark_gru_in_bf16`, `dspark_gru_state_bf16`, `dspark_logits_f32`, `dspine_refine_step_f32`, `topk_f32`).

## CUDA 12.9 vs Reference CUDA 13.4 Note

The original C++ repository targets CUDA 13.4 (`CMakeLists.txt`). This Rust reimplementation compiles kernels through NVRTC using header-free standard CUDA C builtins, inline PTX `mma.sync`, and driver APIs compatible with CUDA 12.9+ as well as 13.4+.
