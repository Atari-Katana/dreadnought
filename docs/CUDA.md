# CUDA Execution & Kernel Architecture

## Driver & NVRTC Runtime Design

`crates/infernix-core` dynamically loads the NVIDIA CUDA Driver API (`libcuda.so.1`) and NVRTC compiler (`libnvrtc.so`) via `libloading` without compile-time CUDA SDK linking conflicts:

- **Device Discovery & Contexts** (`src/cuda/device.rs`): enumerates GPUs, inspects compute capability (`cc_major`, `cc_minor`), SM count, warp size, and free/total VRAM (`cuMemGetInfo_v2`).
- **Streams, Events & Graphs** (`src/cuda/stream.rs`, `graph.rs`): non-blocking streams, timing events (`cuEventElapsedTime`), CUDA graph capture/instantiate/launch (`cuStreamBeginCapture` / `cuGraphLaunch`).
- **Memory Management** (`src/cuda/memory.rs`, `pool.rs`): RAII `DeviceBuffer`, page-locked `PinnedBuffer`, `GpuArena` bump/reuse pools.

## NVRTC Kernel Suite (`crates/infernix-ops/kernels/`)

14 `.cu` kernel files plus 5 headers compiled at runtime against the active GPU architecture (verified on RTX 5060 Ti `sm=12.0` under driver 620.73.04 with both CUDA 12.9 and CUDA 13.4.3 NVRTC):

- **Shared Device Math Header**: `device_math.cuh`
- **Tiled Tensor Core BF16 & Quantized / Fused GEMM**: `linear_tiled.cu` (`linear_bf16_tiled_kernel`), `linear_quant_tc.cu` (`linear_bf16_gemv_vec4` for `M < 8` & `linear_quant_tiled_tc` PTX `mma.sync` across `Fp8Row`, `Fp8G32E8M0`, `RowSplit`, `Nvfp4`), and `linear_fused.cu` (`linear_add`, `linear_pair`, `linear_swiglu`). On RTX 5060 Ti (`M=32, N=4096, K=4096`), `ops_linear_tiled` measures `50.82 us` (`21.13 TFLOPS`) vs `686.09 us` (`1.57 TFLOPS`) for `linear_row.cu` (`13.50x` speedup).
- **Row & Block Linear / Quantized GEMM**: `linear_row.cu`, `linear_block.cu` (`M < 8` fallback, Q2–Q8 `RowSplit`, `Fp8Row`, `Fp8G32E8M0` MXFP8, `Nvfp4`/`Nvfp4Mul`, `Rg16` NVFP4).
- **Attention & KV Cache**: `attention_kv.cu` (BF16 flash prefill & paged decode) plus `kv_cache_quant.cu` (+ `kv_cache_codecs.cuh`, `kv_cache_vq2_tables.cuh`) implementing GPU append & paged attention across all 8 `KvCacheStorage` profiles (`bf16`, `int8`, `fp8`, `nvfp4`, `k8v4`, `vq2`, `k4v2`, `bf16p`).
- **Fused Mixer Projections**: `mixer_proj.cu` (`attn_input_proj`, `gdn_input_proj`, `gdn_gating_proj`, `hyper_connection_mix`, `ple_embed_fp8`, `ple_project`).
- **GGML Kernels**: `ggml_ops.cu` (+ `ggml_tables_a.cuh`, `ggml_tables_b.cuh`) decoding all 13 GGUF/GGML formats (`ggml_linear_bf16`, `ggml_embed_bf16`).
- **Lossless Deterministic Kernels**: `lossless_ops.cu` (`lossless_linear`, `lossless_attention`, `lossless_gated_delta_rule` using fixed-order FP64 wide accumulation, 0-ULP match vs FP64 oracle).
- **Recurrent Gated DeltaNet**: `linear_attention.cu` (`causal_conv1d_silu_bf16`, `gdn_gating_f32`, `gated_delta_rule_f32`).
- **Normalization & Position**: `norm_rope.cu` (RMSNorm with offset/residual/QKV/RoPE epilogues, LayerNorm, L2Norm, 1D RoPE & 3D MRoPE).
- **Elementwise & Mixing**: `elementwise.cu`, `stream_mix.cu` (`block_residual_mix_bf16`, `broadcast_streams_bf16`, `gated_blend_bf16`).
- **MoE & Adapters**: `moe.cu`, `adapters.cu` (PEFT LoRA + `ablate-direction-v3` + `tanh_softcap`).
- **Sampling**: `sampling.cu` (`apply_token_mask_f32`, `argmax_f32`, `sample_logits_f32`).

Additionally, `crates/infernix-models/src/drafter_kernels.rs` embeds `drafter_kernels.cu` compiled through NVRTC `KernelCache` for neural drafter execution (`dflash_conv_op_bf16`, `dflash_selector_step_f32`, `dspark_fill_mask_bf16`, `dspark_gru_in_bf16`, `dspark_gru_state_bf16`, `dspark_logits_f32`, `dspine_refine_step_f32`, `topk_f32`).

## CUDA 12.9 vs CUDA 13.4 Note

The original C++ repository targets CUDA 13.4 (`CMakeLists.txt`). User-space CUDA Toolkit `13.4.3` (`V13.4.92`) is installed at `~/.local/cuda-13.4` and verified compiling & executing `-arch=sm_120a` on RTX 5060 Ti with default GCC `16.2.1` (`libnvrtc.so.13.4.92`), while Rust NVRTC kernels also remain compatible with system CUDA `12.9`.
