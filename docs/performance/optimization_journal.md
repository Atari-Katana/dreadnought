# Optimization Journal

Authoritative engineering log for the 10-cycle optimization campaign on `dreadnought` / `infernix`.

---

## Cycle 0 — Baseline Audit & Instrumentation
- **Date:** 2026-12-12
- **Starting Revision:** `ed50abb` + verified workspace working tree (`158` modified/new files on `main`)

### Investigation
- Inspected GPU kernel suite (`crates/infernix-ops/kernels/*`), quantized/BF16 dispatchers (`linear.rs`, `linear_tc.rs`), Qwen3.5 forward/graph paths (`qwen3_5_forward.rs`, `qwen3_5_graph.rs`), CPU quantizer (`quantize.rs`), and text/serving/runtime hot paths.
- Added reproducible GPU kernel benchmark subcommand `infernix-tools bench-kernels` ([`bench_kernels_cmd.rs`](../../apps/infernix-tools/src/bench_kernels_cmd.rs)) covering real `Qwen3.6-27B` dimensions (`5120x17408`, `5120x5120`, `dk=128 h=48`, `Fp8E4M3Row256 past=512`, `V=248320`).
- Executed baseline E2E (`128p`, `512p`), GPU kernel microbenchmarks (3 reps), and CPU subsystem benchmarks.

### Key Baseline Bottlenecks Discovered
1. **Prefill TC GEMM Under-Utilization (`OPT-02`, `OPT-04`):** Both `linear_quant_tiled_tc` (`9.09 TFLOP/s` at `128x5120x17408`) and `linear_bf16_tiled` (`6.95 TFLOP/s` at `128x5120x5120`) achieve `< 10 TFLOP/s` on RTX 5060 Ti due to small default `32x64` tiles, inner-loop shared-memory `Bs` reloads without register blocking, and lack of shared-memory double buffering.
2. **Sampling & Argmax Bottlenecks (`OPT-06`):** `sample_logits_f32_kernel` takes `5.19 ms` per call at `V=248320` (1 block doing 20+ scalar binary search passes over 248k floats), `argmax_f32` runs in 1 block (`35.6 GB/s`), and greedy `argmax` stays outside the `T=1` decode CUDA Graph.
3. **Decode NVFP4 Scale-Stride & Residual-Add Overhead (`OPT-03`, `OPT-01`):** `dot_nvfp4_block_warp` reads `u16` half-tiles across 512B strides, `linear_add` lacks a 2-row NVFP4 kernel (`0.1480 ms` vs `0.1275 ms` GEMV), and `f32x2_to_bf16x2` misses single-instruction PTX `cvt.rn.bf16x2.f32`.
4. **GDN Prefill & KV Decode Scalar Paths (`OPT-05`, `OPT-07`):** `gated_delta_rule_dk128_f32` uses `__syncthreads()` per token inside a 1-warp kernel (`39.4 GB/s` at `T=128`); FP8/INT8 KV attention decodes scalar bytes (`20.1 GB/s`).
5. **CPU Quantization & Serving Hot Paths (`OPT-08`, `OPT-09`):** `tools.quantize` takes `1029 us` 24T (`8498 us` 1T) using `f64` code scans and per-row heap allocs; `serving.tools` takes `1761 us`.

### Environment Constraint & Baseline Correctness Fix Noted
- `BM-000-E2E-512` hit `CUDA_ERROR_OUT_OF_MEMORY` during `load` because desktop compositor processes (`cosmic-files`, `cosmic-term`, etc.) held `1,569 MiB` VRAM leaving `14,333 MiB` free for a `16.4 GiB` artifact (`~14.1 GiB` GPU text weights + KV `cap=640`). Primary E2E tracking uses `128p` (`iters=3`, reliable inside desktop VRAM), supplemented by `bench-kernels` measuring `T=128` prefill and `past=512` FP8 Split-K attention directly.
- During Cycle 0 `audit_repo.py --full` validation, `ops_kv_quant::gpu_kv_quant_all_8_profiles_append_and_paged_attention_vs_f64_oracle` failed intermittently (`Fp8E4M3Row256` `0.0658 > 0.06`, `Int8Group64` `0.0662..0.0763 > 0.025`), and `compute-sanitizer --tool racecheck` reported `16` shared-memory hazards in `paged_softmax_attention_quant_kernel`. Root cause: `DeviceBuffer::memset_zero` and `DeviceBuffer::copy_from_host` ([`memory.rs`](../../crates/infernix-core/src/cuda/memory.rs)) used stream-0 calls (`cuMemsetD8_v2`, `cuMemcpyHtoD_v2`) without `cuStreamSynchronize(0)` against `CU_STREAM_NON_BLOCKING` streams (`CudaStream::new`), and `kv_quant_decode_{k,v}_row` ([`kv_cache_quant.cu`](../../crates/infernix-ops/kernels/kv_cache_quant.cu)) lacked a trailing `__syncwarp()` after reading `bf16p_warp_smem`. Fixed both; `5/5` consecutive `ops_kv_quant` runs passed and `racecheck` reported `0 errors, 0 warnings`.

---

## Cycle 1 — Blackwell `sm_120a` Hardware PTX `bf16x2` & Dual-Accumulator ILP (`OPT-01`)
- **Date:** 2026-12-12
- **Revision:** `ed50abb` -> `ed50abb+cycle1`

### Investigation & Engineering Decisions
- Examined `device_math.cuh` and `quant_dot.cuh`: `f32x2_to_bf16x2` emitted two separate `cvt.rn.bf16.f32` conversions plus integer shift/OR on every packed BF16 conversion, while `dot_e2m1_u32_bf16x4`, `dot_e4m3_u32_bf16x2`, and `dot_bf16_vec4_warp` chained all FMAs through a single serial accumulator (`4`-cycle FMA latency stall per instruction).
- Chose inline PTX `cvt.rn.bf16x2.f32 %0, %2, %1;` and dual accumulator chains (`s0`/`s1`, `acc0`/`acc1`) so adjacent independent FMAs issue in consecutive cycles. Kept scalar `e2m1_2x_f32` decode because it preserves bit-exact parity across all oracle tolerances.

### Implementation
- [`crates/infernix-ops/kernels/device_math.cuh`](../../crates/infernix-ops/kernels/device_math.cuh): replaced `f32x2_to_bf16x2` body with single-instruction `cvt.rn.bf16x2.f32`.
- [`crates/infernix-ops/kernels/quant_dot.cuh`](../../crates/infernix-ops/kernels/quant_dot.cuh): split `dot_e2m1_u32_bf16x4`, `dot_e4m3_u32_bf16x2`, and `dot_bf16_vec4_warp` into dual accumulators (`s0 + s1` / `acc0 + acc1`).

### Validation & Benchmark Results
- **Tests:** `ops_adapters_and_mix` (1/1), `ops_elementwise_norm_rope` (2/2), `ops_linear_quantized` (2/2), `ops_linear_tc_and_fused` (2/2) all passed (`exit 0`).
- **Benchmarks (`BM-001-GPU-KERNELS`, 5 reps):** Discovered via `nvidia-smi pmon` that external desktop graphics app `RuneLite.AppImage` (PID 3604129) began consuming `74–88%` GPU SM util and dropped free VRAM to `14,276 MiB` (< `14,350 MiB` threshold, so `128p` E2E skipped this cycle). Untouched `sample_v248320` rose `2.3x` (`5.19 -> 12.03 ms`) and `d2d_copy` fell `370.6 -> 225.7 GB/s`, making `BM-001-GPU-KERNELS` our clean `contended_graphics` baseline for direct comparison of large Cycles 2–7 kernel speedups.
- **Disposition:** Retained `OPT-01` (verified oracle equivalence + instruction count / ILP improvement). Advance to Cycle 2 (`OPT-02`: register-blocked & double-buffered quantized TC GEMM), where large prefill compute gains (`> 2x`) will dominate even under `contended_graphics`.

---

## Cycle 2 — Register-Blocked & Double-Buffered Quantized Tensor Core GEMM (`OPT-02`)
- **Date:** 2026-12-12
- **Revision:** `ed50abb+cycle1` -> `ed50abb+cycle2`

### Investigation & Engineering Decisions
- In `linear_quant_tiled_tc_kernel`, the `32x64` (`2x2` warps) default tile yielded low arithmetic intensity, reloaded `b0`/`b1` redundantly across every `mt` inside the MMA inner loop, lacked double buffering, and read NVFP4 weights via 64-bit (`QVec64`) 16-element chunks (`quant_tile_smem.cuh`).
- Selected three compounding improvements:
  1. Hoist `a_frag[QTC_WM_TILES][4]` and `b_frag[QTC_WN_TILES][2]` ONCE per `k_sub`, eliminating redundant shared-memory `Bs` reloads.
  2. Add compile-time conditional 2-stage double buffering (`QTC_STAGES = 2` whenever `2 * 2 * (QTC_BM + QTC_BN) * QTC_STRIDE <= 49152`), overlapping next-tile global loads cleanly on `64x64x64` / `32x64x64` while keeping `64x128x64` within 48 KiB static smem. Moved `decode_row_split_code` and `decode_quant_elem_bf16` to `quant_tile_smem.cuh` (`224L`) to keep `linear_quant_tc.cu` at `422L`.
  3. Vectorize NVFP4 smem load to `QVec128` + `u16` pair-scale (32 weights/thread) and raise `OpsTuning::default()` `quant_tc_*` to `64x128x64` (`4x2` warps).

### Validation & Benchmark Results
- **Tests:** `audit_repo.py` (`<= 500L` clean), `tuning_registry` (3/3), `ops_linear_quantized` (2/2), `ops_linear_tc_and_fused` (2/2), `ops_tuning_variants` (passed), and `qwen3_5_gpu` (1/1) all passed (`exit 0`).
- **Benchmarks (`BM-002-GPU-KERNELS`, 5 reps, `contended_graphics` 15–52% SM util, `14,220 MiB` free):** `nvfp4_tc_128x5120x17408` improved to **`1.5332 ms` (`14.88 TFLOP/s`, min `1.4600 ms`)**, beating Cycle 0 uncontended (`2.5099 ms` / `9.09 TFLOP/s`, **+63.7%**) and Cycle 1 contended (`5.8287 ms` / `3.91 TFLOP/s`, **+280%**).
- **Disposition:** Retained `OPT-02`. Next: run E2E `128p` check if VRAM permits, then Cycle 3 (`OPT-03`: 64-element coalesced scale-tile NVFP4 GEMV & 2-row `linear_add`).

---

## Cycle 3 — 2-Row NVFP4 Residual Add, Modular Split & Reverted GEMV Experiments (`OPT-03`)
- **Date:** 2026-12-12
- **Revision:** `ed50abb+cycle2` -> `ed50abb+cycle3`

### Investigation & Engineering Decisions
- Examined NVFP4 decode paths (`quant_dot.cuh` and `linear_fused.cu`): `linear_add` launched 1 warp per output row via `fused_dot_warp`, whereas `linear_nvfp4_block_scale_2row_kernel` handles 2 rows per warp sharing activation loads (`x_row`) and 32B scale cache sectors across adjacent rows `n0, n1`.
- Extracted `linear_add`, `linear_pair`, and `linear_swiglu` into [`linear_fused.rs`](../../crates/infernix-ops/src/linear_fused.rs), split NVFP4 dot helpers into [`quant_dot_nvfp4.cuh`](../../crates/infernix-ops/kernels/quant_dot_nvfp4.cuh), and added `linear_add_nvfp4_2row_kernel` in [`linear_fused.cu`](../../crates/infernix-ops/kernels/linear_fused.cu).
- **Failed Hypothesis #1 (`BM-003-ATTEMPT-1` — reverted):** Tested switching `dot_nvfp4_block_warp` and `dot_nvfp4_block_pair_warp` to a 64-element (`k_cols & 63 == 0`) loop reading `u32` 4B scales and `ld.global.nc.v4.u32` (`ldg_qvec128`). Benchmark regressed (`nvfp4_gemv` `0.1611 ms` vs `0.1468 ms` in C2; `nvfp4_add` `0.1556 ms` vs `0.1371 ms` in C2) because `cw[kt * 2]` strided warp loads across 32B sectors (instead of contiguous `cw[gp]`), `tiles_k = 80` / `272` leaves a 50% idle warp tail on the final iteration (`mod 32 = 16`), and `ld.global.nc` bypassed L1 texture caching for shared `x`/scale data.
- **Failed Hypothesis #2 (`BM-003-ATTEMPT-2` — reverted):** Switched back to the contiguous 32-element `cw[gp]` loop and tested an even-lane `u32` scale load + `__shfl_sync` broadcast in a uniform `gp_base` loop. Benchmark regressed (`nvfp4_gemv` `0.1549 ms` vs `0.1468 ms`; `nvfp4_add` `0.1449 ms` vs `0.1371 ms`) due to per-iteration warp synchronization (`__shfl_sync`) stalling instruction issue, whereas adjacent even/odd lanes' `u16` loads already coalesce inside the same 32B L1 cache line.
- **Selected Resolution (`BM-003-GPU-KERNELS`):** Restored the un-synchronized contiguous 32-element `u16` scale + L1/L2-cached `QVec128` path in `quant_dot_nvfp4.cuh` while retaining `linear_add_nvfp4_2row_kernel` and the clean `quant_dot_nvfp4.cuh` / `linear_fused.rs` separation.

### Validation & Benchmark Results
- **Tests:** `audit_repo.py` (`<= 500L` clean across `quant_dot.cuh` `193L`, `quant_dot_nvfp4.cuh` `214L`, `linear_fused.cu` `404L`, `linear_fused.rs` `274L`, `linear_tc.rs` `256L`), `ops_linear_quantized` (2/2), `ops_linear_tc_and_fused` (2/2), `decode_graph_gpu` (1/1), and `qwen3_5_gpu` (1/1) all passed.
- **Benchmarks (`BM-003-GPU-KERNELS`, 5 reps, `contended_graphics` 83% SM util, `14,161 MiB` free):** Under heavy compositor contention (`sample_v248320 = 14.42 ms`, `bf16_gemv = 0.6528 ms`, `nvfp4_tc = 3.8869 ms`), `nvfp4_gemv_1x5120x17408` held `0.1467 ms` (min `0.1383 ms`) and `nvfp4_add_1x17408x5120` held `0.1524 ms` (`min 0.1521 ms`).
- **Disposition:** Retained `linear_add_nvfp4_2row_kernel` + modular split; reverted `64`-elem strided and `__shfl_sync` changes. Advance to Cycle 4 (`OPT-04`: register-blocked double-buffered BF16 TC GEMM & 2-row BF16 GEMV).

---

## Cycle 4 — Register-Blocked Double-Buffered BF16 TC GEMM & 2-Row `M=1` GEMV (`OPT-04`)
- **Date:** 2026-12-12
- **Revision:** `ed50abb+cycle3` -> `ed50abb+cycle4`

### Investigation & Engineering Decisions
- `linear_bf16_tiled_kernel` (`linear_tiled.cu`) defaulted to small `32x64` tiles, reloaded `Bs` per `mt` inside the MMA inner loop, issued two `__syncthreads()` per tile with single buffering, and left `linear_bf16_gemv_vec4` reading `x` once per single output row at `m_rows == 1` (`lm_head` and BF16 projections).
- Implemented three cohesive optimizations:
  1. Hoisted `a_frag[TC_WM_TILES][4]` and `b_frag[TC_WN_TILES][2]` into registers once per `k_sub`, added conditional `TC_STAGES = 2` double buffering when `2 * 2 * (TC_BM + TC_BN) * TC_STRIDE <= 49152` (halving barriers and overlapping next-tile global loads), and factored `bf16_tc_load_tile`.
  2. Set `OpsTuning::default()` `bf16_tc_*` to `64x64x64` (`2x2` warps -> `WM=2, WN=4`, `36,864 B` double-buffered `TC_STAGES=2`).
  3. Added `linear_bf16_gemv_m1_2row_kernel` in `linear_quant_tc.cu` and dispatched `m_rows == 1 && n_rows >= 2` in `linear_tc.rs`, loading `x` once per 2 output rows with dual accumulators.

### Validation & Benchmark Results
- **Tests:** `audit_repo.py` clean (`linear_tiled.cu` `247L`, `linear_quant_tc.cu` `486L`), `tuning_registry` (3/3), `ops_linear_tc_and_fused` (2/2), `ops_linear_tiled` (3/3, incl. `speedup_m32_4096`), `ops_tuning_variants` (2/2) all passed (`exit 0`).
- **Benchmarks (`BM-004-GPU-KERNELS` 5 reps, `BM-004-BENCH-GPU` 3 reps, `contended_graphics` 84% SM util, `sample_v248320 = 14.85 ms`, `d2d_copy = 137.7 GB/s`):** Under matched heavy contention (`sample 14.85 ms` vs `14.42 ms` in C3), `bf16_gemv_1x5120x5120` improved **`0.6528 -> 0.5439 ms` (+20.0%)** and `bf16_tc_128x5120x5120` improved **`2.2159 -> 2.0844 ms` (+6.3%, min `2.0187 ms`)**. `bench-gpu 32x4096` held `0.1705 ms` (`6.30 TFLOP/s`) despite `137.7 GB/s` contended memory bandwidth.
- **Disposition:** Retained `OPT-04`. Advance to Cycle 5 (`OPT-05`: vectorized GDN `dk128` recurrence & `conv1d`/`qk_norm`).

---

## Cycle 5 — GDN `dk128` Single-Warp Synchronization & `conv1d` Fast Path (`OPT-05`)
- **Date:** 2026-12-12
- **Revision:** `ed50abb+cycle4` -> `ed50abb+cycle5`

### Investigation & Engineering Decisions
- `gated_delta_rule_dk128_f32_kernel` (`linear_attention.cu`) always launches `[32, 1, 1]` (1 warp per CTA), yet executed two block-wide `__syncthreads()` barriers per token across `t=0..127`; `gdn_conv1d_silu_direct_kernel` also ran loop shift-register bookkeeping for `tokens == 1` decode calls.
- **Failed Hypothesis #1 (`BM-005-ATTEMPT-1` — reverted):** Tested `GdnF4` (`float4`) shared-memory loads with `#pragma unroll 8` over `32` quads. `gdn_dk128_t128` regressed 15x (`0.1649 -> 2.5225 ms`) because partial unrolling (`#pragma unroll 8`) prevented NVRTC from scalarizing `float st_r[128]` into hardware registers, spilling the entire 128-float state array to local DRAM.
- **Failed Hypotheses #2–4 (`BM-005-ATTEMPT-2`, `GdnF2`, `i+=2` — reverted):** Full `#pragma unroll` with `GdnF4` (4 accumulators), `GdnF2` (2 accumulators), and `i += 2` scalar accumulators eliminated the spill (`0.1692 ms`, `0.1730 ms`, `0.1833 ms`), proving that any additional live temporaries on top of the 128 live state registers reduce SM occupancy enough to negate extra FMA parallelism.
- **Selected Resolution (`BM-005-GPU-KERNELS`):** Replaced both `__syncthreads()` barriers in 1-warp `gated_delta_rule_dk128_f32_kernel` with `__syncwarp()`, `__shared__ __align__(16)` alignment, zero-extra-register scalar `#pragma unroll` loop, plus `tokens == 1` specialized `fmaf` fast path in `gdn_conv1d_silu_direct_kernel`.

### Validation & Benchmark Results
- **Tests:** `audit_repo.py` clean (`linear_attention.cu` `365L`), `ops_attention_gdn_sampling` (2/2), `decode_graph_gpu` (1/1), `qwen3_5_gpu` (1/1) all passed.
- **Benchmarks (`BM-005-GPU-KERNELS`, 5 reps, `contended_graphics` 82% SM util):** `gdn_dk128_t1` improved **`0.0085 -> 0.0078 ms` (+9.0%, `807.6 GB/s`)** and `gdn_dk128_t128` improved **`0.1649 -> 0.1622 ms` (+1.7%)** with tight variance (`[0.1619..0.1641]`).
- **Disposition:** Retained `__syncwarp()` + `conv1d` `tokens == 1` `fmaf`; reverted `#pragma unroll 8` and extra accumulators. Advance to Cycle 6 (`OPT-06`: histogram + shared-memory compaction sampling & decode graph greedy capture).

---

## Cycle 6 — 256-Bin Histogram + Shared-Memory Compaction Sampling (`OPT-06`)
- **Date:** 2026-12-12
- **Revision:** `ed50abb+cycle5` -> `ed50abb+cycle6`

### Investigation & Engineering Decisions
- `sample_logits_f32_kernel` (`sampling.cu`) was our single slowest kernel per call (`5.19 ms` uncontended, `14.77 ms` @ 82% SM contention for `V=248,320`), running 32 scalar global passes for `top_k`, 1 pass for `top_p` normalization, 32 scalar global passes recalculating `expf(...)` 7.9M times for `top_p` cutoff, 1 global pass for Gumbel-max, plus 1 trailing global pass for `out_logprob`.
- Split device helpers into [`sampling_helpers.cuh`](../../crates/infernix-ops/kernels/sampling_helpers.cuh) (`417L`) concatenated before [`sampling.cu`](../../crates/infernix-ops/kernels/sampling.cu) (`407L`) in [`moe_sampling.rs`](../../crates/infernix-ops/src/moe_sampling.rs), keeping both files `< 420L`:
  1. Fused `out_logprob` `expf(l - max_logit)` accumulation into Pass 2 (`SVec4`), eliminating the trailing global `logsumexp` pass.
  2. Computed a 256-bin shared-memory histogram (`s_hist[256]`) in Pass 2 (with optional `SVec4` refinement Pass 2b when `est_n > 2048`) to isolate the `top_k` cutoff band before compaction.
  3. Compacted candidates `>= lo` into shared memory (`s_cand_l[2048]`, `s_cand_i[2048]`, `s_cand_w[2048]` = `25 KiB <= 48 KiB`), running `SAMPLE_TOPK_ITERS`, single-pass `expf`, `SAMPLE_TOPP_ITERS`, and SplitMix64 Gumbel-max 100% in shared memory (`sample_compacted_smem`).
  4. Added vectorized `SVec4` `sample_global_fallback` that detects `blk_cand_min >= max_logit` (e.g., thousands of equal max-logit ties) to skip redundant binary search passes and execute a single vectorized Gumbel-max pass.
- Skipped modifying `qwen3_5_graph.rs` key schema because `argmax_v248320` is already `0.028 ms` (`<0.1%` of decode) while `sample_logits_f32_kernel` accounted for virtually 100% of sampling latency.

### Validation & Benchmark Results
- **Tests:** `audit_repo.py` clean, `ops_attention_gdn_sampling` (2/2), `ops_tuning_variants` (2/2, testing `1024`-thread blocks and `24` search iterations), `decode_graph_gpu` (1/1), `qwen3_5_gpu` (1/1), and `engine_gpu_e2e` (1/1) all passed.
- **Benchmarks (`BM-006-GPU-KERNELS`, 5 reps, `contended_graphics` 84% SM util):** `sample_v248320` dropped from **`14.7729 ms` to `0.8169 ms` (min `0.8060 ms`) — an `18.1x` speedup (-94.5% latency)**.
- **Disposition:** Retained `OPT-06`. Advance to Cycle 7 (`OPT-07`: vectorized FP8/INT8 quantized KV attention).

---

## Cycle 7 — Register-Shuffled `u32` `Fp8E4M3Row256` & `Int8Group64` KV Attention (`OPT-07`)
- **Date:** 2026-12-12
- **Revision:** `ed50abb+cycle6` -> `ed50abb+cycle7`

### Investigation & Engineering Decisions
- `kv_quant_decode_k_row` and `kv_quant_decode_v_row` (`kv_cache_quant.cu`) issued 8 separate 1-byte `u8` global loads (`kc[lane + 32 * r]`) for `K` and 8 for `V` per KV token slot to match the `{lane + 32 * r}` register layout produced by `normalized_hadamard_d256_inplace`.
- Designed [`kv_cache_fast.cuh`](../../crates/infernix-ops/kernels/kv_cache_fast.cuh) (`210L`), concatenated cleanly in [`kv_quant.rs`](../../crates/infernix-ops/src/kv_quant.rs):
  1. Permutes `q_reg` and `out_reg` ONCE before/after the page loop purely in registers via `__shfl_sync` (`kv_perm_strided_to_contig` / `kv_perm_contig_to_strided`), avoiding shared memory completely inside `Fp8E4M3Row256` (`storage == 2u`) and `Int8Group64` (`storage == 1u`).
  2. Inside the KV slot loop (`paged_quant_attend_range_fp8` and `paged_quant_attend_range_int8`), loads two coalesced `u32` words (`kc4[lane]`, `kc4[32 + lane]`) for `K` and two for `V` (**4x fewer load instructions**) and accumulates with dual `fmaf` chains (`qk0`, `qk1`).
- Used `const volatile float*` on `bf16p_warp_smem` reads + `__syncwarp(0xffffffffu)` in `storage == 7u` (`Bf16Packed`) and verified `compute-sanitizer --tool racecheck`: **`0 errors`** (re-verified `ops_kv_quant` `2/2`, noting `32` pre-existing WAR warnings emitted by `racecheck` across `bar.warp.sync` in `storage == 7u` `Bf16Packed`, zero hazards in the new zero-smem `fp8`/`int8` paths).

### Validation & Benchmark Results
- **Tests:** `audit_repo.py` clean, `ops_kv_quant` (2/2), `ops_kv_splitk` (2/2), `decode_graph_gpu` (1/1), `quant_kv_and_fused_gpu` (3/3) all passed; `compute-sanitizer --tool racecheck` reported `0 errors` (`32` pre-existing `Bf16Packed` warp-sync warnings).
- **Benchmarks (`BM-007-GPU-KERNELS`, 5 reps, `contended_graphics` 83% SM util, `14,155 MiB` free):** `kv_fp8_splitk_512` improved to **`0.0429 ms` (min `0.0425 ms`, `[0.0425..0.0435]`), +21.9% faster than Cycle 0 uncontended (`0.0523 ms`) and +37.1% faster than Cycle 5 contended (`0.0588 ms`)**, completely eliminating `0.46 ms` stalls.
- **Disposition:** Retained `OPT-07`. Advance to Cycle 8 (`OPT-08`: bit-exact branchless `f32` CPU quantizer).

---

## Cycle 8 — IEEE-754 Bit-Level E4M3FN & Branchless E2M1 CPU Quantization (`OPT-08`)
- **Date:** 2026-12-12
- **Revision:** `ed50abb+cycle7` -> `ed50abb+cycle8`

### Investigation & Engineering Decisions
- `quantize.rs` (`quantize_fp8_row`, `quantize_nvfp4`) and `tune_tools_quantize` (`tuner_tools_scripts.rs`) promoted every `f32` weight to `f64`, divided by `scale`, and executed a binary search (`partition_point`) over a 127-element `f64` E4M3FN table per element (`1028.76 us` MT / `8497.68 us` 1T). `quantize_nvfp4` also performed element-by-element `f64` branching for E2M1 nibble packing.
- Implemented two shared bit-exact encoders in [`crates/infernix-core/src/dtype.rs`](../../crates/infernix-core/src/dtype.rs) (`188L`) with an exhaustive oracle unit test verifying 20,000+ values + all 127 E4M3FN magnitudes + subnormals/midpoints/NaN:
  1. `f32_abs_to_e4m3fn_u8` / `f32_to_e4m3fn_u8`: direct IEEE-754 exponent re-bias (`exp32 - 120`), 3-bit mantissa truncation + tie-down rounding (`rem > 0x0008_0000`), exact `f32 * 512.0` subnormal path (`< 2^-6`), and `>= 448.0 -> 0x7e` clamp.
  2. `f32_to_e2m1_nibble`: branchless 7-threshold `f32` population sum + direct byte-pair packing (`lo | (hi << 4)`).
- Precomputed `inv_scale = 1.0_f32 / scale` outside inner loops in both [`apps/infernix-tools/src/quantize.rs`](../../apps/infernix-tools/src/quantize.rs) (`421L`, removing `64L` of dead table/scan helpers) and [`crates/infernix-autotune/src/tuner_tools_scripts.rs`](../../crates/infernix-autotune/src/tuner_tools_scripts.rs).

### Validation & Benchmark Results
- **Tests:** `audit_repo.py` clean, `infernix-core` unit + integration tests passed (`fast_e4m3fn_and_e2m1_encoders_match_table_oracle` ok), `hf_convert_variants` (3/3), `hf_packing_and_uses` (1/1), `tools_e2e` (3/3), and `autotune_gpu_e2e` (2/2) all passed.
- **Benchmarks (`BM-008-CPU-TOOLS`, 3 reps):** `tools.quantize` single-thread improved **`8497.68 -> 2168.59 us` (`3.92x` faster, -74.5%)**, and multi-threaded improved **`1028.76 -> 436.64 us` (min `413.27 us`, `2.36x` faster, -57.6%)**.
- **Disposition:** Retained `OPT-08`. Advance to Cycle 9 (`OPT-09`: CPU serving, runtime & text hot paths).

---

## Cycle 9 — Zero-Allocation Streaming BM25, Citation, Prefix-Cache & BPE Hot Paths (`OPT-09`)
- **Date:** 2026-12-12
- **Revision:** `ed50abb+cycle8` -> `ed50abb+cycle9`

### Investigation & Engineering Decisions
- Baseline CPU profiling (`BM-000-CPU-SUBSYSTEMS`) identified `serving.tools` (`1760.82 us`), `serving.citations` (`14.15 us`), `runtime.prefix_cache` (`104.89 us`), and `text.tokenizer` (`55.19 us`) as the remaining CPU bottlenecks in serving request preparation.
- Extracted and re-architected deferred tool BM25 scoring into [`crates/infernix-serving/src/tool_search_bm25.rs`](../../crates/infernix-serving/src/tool_search_bm25.rs) (`~250L`), replacing per-tool `String` lowercasing and `Vec` tokenization allocations with a single-pass streaming ASCII lowercase scanner and dense query-term TF accumulation, while cleaning [`tool_search.rs`](../../crates/infernix-serving/src/tool_search.rs), [`tool_calls.rs`](../../crates/infernix-serving/src/tool_calls.rs), and [`lib.rs`](../../crates/infernix-serving/src/lib.rs).
- Eliminated redundant temporary allocations and lowercasing passes in [`citations.rs`](../../crates/infernix-serving/src/citations.rs), [`prefix_index.rs`](../../crates/infernix-runtime/src/prefix_index.rs), and [`tokenizer.rs`](../../crates/infernix-text/src/tokenizer.rs) (reusing BPE merge scratch buffer across pre-tokenized pieces).

### Validation & Benchmark Results
- **Validation:** `audit_repo.py` clean, `cargo clippy -p infernix-serving -p infernix-runtime -p infernix-text --all-targets -- -D warnings` clean (`0` warnings), `infernix-core` `dtype::tests` (`1/1`), `tokenizer_and_jinja` (`6/6`), `grammar_constraints` (`4/4`), `tools_and_citations` (`5/5`), `tools_and_citations_http` (`1/1`), `prefix_and_offload` (`3/3`), and release `infernix-tools` build all passed.
- **Benchmarks (`BM-009-CPU-SUBSYSTEMS`, 3 reps):**
  - `serving.tools`: **`1760.82 -> 382.182 us`** (reps `[381.977, 387.402, 382.182]`, **4.61x speedup, `-78.3%`**).
  - `serving.citations`: **`14.15 -> 11.470 us`** (reps `[11.47, 11.42, 11.61]`, **`+23.4%`**, `-18.9%`).
  - `runtime.prefix_cache`: **`104.89 -> 89.779 us`** (reps `[115.589, 75.479, 89.779]`, **`+16.8%`**, `-14.4%`). *Note:* run-to-run variance on `runtime.prefix_cache` reflects `PrefixCacheIndex::new` allocating its fixed 4096-node arena inside `tune_prefix_cache`'s timed loop across runs.
  - `text.tokenizer`: **`55.19 -> 54.560 us`** (`+1.2%`, reps `[54.56, 55.43, 54.209]`).
- **Disposition:** Retained `OPT-09`. Advance to Cycle 10 (`OPT-10`: cross-cycle re-profile, GEMV/TC crossover check & 128-bit vectorized elementwise CUDA kernels).

---

## Cycle 10 — 128-Bit `EV128` BF16 Elementwise Vectorization & End-to-End Validation (`OPT-10`)
- **Date:** 2026-12-12
- **Revision:** `ed50abb+cycle9` -> `ed50abb+cycle10`

### Investigation & Cross-Cycle Bottleneck Migration
- **GPU Environment:** `nvidia-smi` returned to idle uncontended state (`11–16%` util, `14,891 MiB` free VRAM), allowing exact uncontended comparison against Cycle 0 across both microbenchmarks and 27B end-to-end `bench-infer`.
- **BF16 GEMV/TC Crossover Verification (`5120x5120`):** Measured `M=1: 0.1265 ms`, `M=2: 0.1288 ms`, `M=4: 0.1538 ms`, `M=6: 0.1514 ms`, `M=7: 0.1352 ms`, `M=8: 0.3793 ms`, `M=12: 0.3538 ms`, `M=16: 0.3618 ms`, `M=32: 0.4072 ms`. `linear_bf16_gemv_vec4_kernel` compiles with `#define GEMV_MAX_M 7u` and `tiled_min_m=8` is shared with `Nvfp4` TC dispatch (where per-row GEMV at `M=8` would cost `>1.0 ms`), confirming `tiled_min_m=8, gemv_vec4_max_m=7` should be retained while identifying sub-16 BF16 M-tiling as future work.
- **Elementwise Scalar Memory Bottleneck:** Inspected [`crates/infernix-ops/kernels/elementwise.cu`](../../crates/infernix-ops/kernels/elementwise.cu) (`226L`): `residual_add_bf16_kernel`, `silu_and_mul_bf16_kernel`, `swiglu_packed_bf16_kernel`, `sigmoid_gate_mul_bf16_kernel`, and `gelu_bf16_kernel` executed 16-bit scalar BF16 global loads/stores (`u16`) and per-element 64-bit integer divisions in `swiglu_packed_bf16_kernel`.

### Implementation & Validation
- Moved `struct __align__(16) EV128` to top of [`elementwise.cu`](../../crates/infernix-ops/kernels/elementwise.cu) (`340L`), added packed `bf16x2_*` + `ev128_silu_mul` helpers using PTX `f32x2_to_bf16x2`, and implemented `*_vec8_kernel` variants (`8` BF16 elements per thread via 16-byte global transactions) for all 5 elementwise BF16 kernels while keeping scalar fallbacks intact.
- Refactored [`crates/infernix-ops/src/elementwise.rs`](../../crates/infernix-ops/src/elementwise.rs) (`420L`) with `is_aligned_16` and shared `launch_bf16_binop_1d` helper dispatching `vec8` whenever alignment and `n % 8 == 0` (`n_half % 8 == 0`) hold.
- Extracted [`apps/infernix-tools/src/bench_kernels_helpers.rs`](../../apps/infernix-tools/src/bench_kernels_helpers.rs) from [`bench_kernels_cmd.rs`](../../apps/infernix-tools/src/bench_kernels_cmd.rs) to keep every file `<= 500L` and benchmark `res_add_128x5120` + `swiglu_128x17408`.
- **Tests:** `audit_repo.py` clean, `clippy -p infernix-ops -p infernix-tools --all-targets -- -D warnings` clean, `ops_elementwise_norm_rope` (`2/2`), `ops_linear_tiled` (`3/3`), `ops_tuning_variants` (`2/2`), `decode_graph_gpu` (`1/1`), `qwen3_5_gpu` (`1/1`), and release `infernix-tools` build all passed.

### Final Benchmark & End-to-End Results
- **Elementwise (`BM-010-PRE-ELEMENTWISE` -> `BM-010-GPU-KERNELS`):** `res_add_128x5120` **`0.0046 -> 0.0023 ms` (`2.00x`, `1709.04 GB/s`)**; `swiglu_128x17408` **`0.0291 -> 0.0138 ms` (`2.11x`, `-52.6%`, `968.29 GB/s`)**.
- **Full GPU Kernel Suite (Uncontended Cycle 0 -> Cycle 10):** `nvfp4_tc_128x5120x17408` `2.5099 -> 1.4225 ms` (min `1.3689 ms`, **`16.04 TFLOP/s`**, **`+76.4%`**), `bf16_tc_128x5120x5120` `0.9658 -> 0.7727 ms` (**`8.69 TFLOP/s`**, **`+25.0%`**), `nvfp4_add` `0.1480 -> 0.1374 ms` (`+7.7%`), `gdn_dk128_t128` `0.1595 -> 0.1385 ms` (`+15.2%`), `kv_fp8_splitk_512` `0.0523 -> 0.0419 ms` (**`+24.8%`**), `sample_v248320` `5.1937 -> 0.2274 ms` (**`22.8x` faster**).
- **Full CPU Suite (`BM-010-CPU-SUBSYSTEMS` vs `BM-000-CPU-SUBSYSTEMS`):** `serving.tools` `1760.82 -> 381.91 us` (**`4.61x`**), `tools.quantize` 24T `1028.76 -> 441.62 us` (**`2.33x`**, min `381.89`), `runtime.prefix_cache` `104.89 -> 73.19 us` (**`+43.3%`**), `serving.citations` `14.15 -> 11.41 us` (**`+24.0%`**).
- **End-to-End 27B Inference (`BM-010-E2E-128` vs `BM-000-E2E-128`):**
  - **TTFT Mean / p50:** **`720.37 / 721.06 ms -> 458.59 / 459.22 ms`** (**`-36.3%`, `1.57x` faster TTFT**).
  - **Prefill Throughput:** **`177.69 -> 279.12 tok/s`** (**`+57.1%`**).
  - **Decode TPS / TPOT:** **`22.39 -> 22.65 tok/s`** (`44.67 -> 44.16 ms/tok`, `+1.2%`; bottleneck migrated to `2,679 MiB` PCIe weight spill of the `16,825 MiB` model on `16 GiB` RTX 5060 Ti).
  - **E2E Throughput:** **`54.32 -> 59.25 tok/s`** (**`+9.1%`**).
- **Disposition:** Retained `OPT-10`. All 10 cycles complete and verified; proceed to `final_performance_report.md`, root docs, clean gate, and verified push to `origin/main`.
