# Benchmark History

Chronological record of actual measured runs on **BEATRICE** (`NVIDIA GeForce RTX 5060 Ti`, `sm_120a`, `16,311 MiB` GDDR7, `AMD Ryzen 9 5900X 24T`, `rustc 1.94.1`, `release` build). Machine-readable records live in [benchmark_history.json](./benchmark_history.json).

## 1. End-to-End Inference (`models/Qwen3.6-27B-nvfp4.infernix`, `conc=1`, `kv=fp8`, `max_new=64`, `warmup=1`, `iters=3`, `INFERNIX_TUNING_PROFILE=none`)

| Benchmark ID | Cycle | Prompt | Load (ms) | TTFT Mean / p50 (ms) | Prefill (tok/s) | Decode Mean / p50 (tok/s) | TPOT (ms/tok) | E2E (tok/s) | Outcome | Notes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `BM-000-E2E-128` | 0 | 128 | 184494.5 | 720.37 / 721.06 | 177.69 | 22.39 / 22.40 | 44.67 | 54.32 | Baseline | Max RSS `2,729,460 KiB`, 10% CPU |
| `BM-000-E2E-512` | 0 | 512 | - | - | - | - | - | - | OOM (env) | `CUDA_ERROR_OUT_OF_MEMORY` at `14,333 MiB` free VRAM (`1,569 MiB` used by desktop compositor) |
| **`BM-010-E2E-128`** | **10** | **128** | **182329.5** | **458.59 / 459.22 (-36.3%!)** | **279.12 (+57.1%!)** | **22.65 / 22.65 (+1.2%)** | **44.16** | **59.25 (+9.1%)** | **Final (retained)** | `14,891 MiB` free VRAM, `2,679 MiB` PCIe weight spill (`weights_mib=16825.5`) bounds M=1 TPOT |

## 2. GPU Kernel Microbenchmarks (`infernix-tools bench-kernels --iters 40 --warmup 8`, median of 3 reps, `none` profile)

| Benchmark ID | Cycle | NVFP4 M=1 GEMV (ms) | NVFP4 M=1 add (ms) | NVFP4 M=128 TC (ms / TFLOP/s) | BF16 M=1 (ms) | BF16 M=128 TC (ms / TFLOP/s) | GDN dk128 T=1 / T=128 (ms) | KV FP8 Split-K 512 (ms) | Argmax V=248k (ms) | Sample V=248k (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `BM-000-GPU-KERNELS` | 0 | 0.1275 | 0.1480 | 2.5099 / 9.09 | 0.1267 | 0.9658 / 6.95 | 0.0077 / 0.1595 | 0.0523 | 0.0279 | 5.1937 |
| `BM-001-GPU-KERNELS` | 1 | 0.2546 (min 0.158) | 0.2682 (min 0.159) | 5.8287 / 3.91 | 0.1617 | 2.0620 / 3.25 | 0.0078 / 0.1597 | 0.0640 | 0.0280 | 12.0273 |
| `BM-002-GPU-KERNELS` | 2 | 0.1468 (min 0.128) | 0.1371 (min 0.131) | **1.5332 / 14.88** | 0.1492 | 1.0775 / 6.23 | 0.0076 / 0.1599 | 0.0525 | 0.0279 | 5.7524 |
| `BM-003-ATTEMPT-1` | 3 (rev) | 0.1611 (reg) | 0.1556 (reg) | 1.5648 / 14.58 | 0.1422 | 1.0794 / 6.22 | 0.0077 / 0.1605 | 0.0526 | 0.0281 | 5.7722 |
| `BM-003-ATTEMPT-2` | 3 (rev) | 0.1549 (reg) | 0.1449 (reg) | 1.5475 / 14.74 | 0.1322 | 1.0636 / 6.31 | 0.0077 / 0.1601 | 0.0526 | 0.0281 | 5.7795 |
| `BM-003-GPU-KERNELS` | 3 | 0.1467 (min 0.138, 83% SM) | 0.1524 (83% SM) | 3.8869 / 5.87 | 0.6528 | 2.2159 / 3.03 | 0.0085 / 0.1638 | 0.0574 | 0.0287 | 14.4231 |
| `BM-004-GPU-KERNELS` | 4 | 0.5516 (min 0.148, 84% SM) | 0.1606 | 3.9717 / 5.74 | **0.5439** (+20%) | **2.0844 / 3.22** (+6.3%) | 0.0085 / 0.1649 | 0.1888 | 0.0283 | 14.8468 |
| `BM-005-ATTEMPT-1` | 5 (rev) | 0.1527 | 0.1626 | 3.9807 / 5.73 | 0.1476 | 2.2831 / 2.94 | 0.0138 / 2.5225 (reg!) | 0.0526 | 0.0286 | 15.2941 |
| `BM-005-ATTEMPT-2` | 5 (rev) | 0.1470 | 0.1637 | 4.1826 / 5.46 | 0.5519 | 2.2894 / 2.93 | 0.0088 / 0.1692 | 0.0576 | 0.0286 | 15.0490 |
| `BM-005-GPU-KERNELS` | 5 | 0.1564 | 0.1555 | 3.8147 / 5.98 | 0.1493 | 2.1493 / 3.12 | **0.0078 / 0.1622** (+9% T=1) | 0.0588 | 0.0283 | 14.7729 |
| `BM-006-GPU-KERNELS` | 6 | 0.1511 | 0.1533 | 3.9089 / 5.84 | 0.6724 | 2.2449 / 2.99 | 0.0078 / **0.1584** | 0.4641 | 0.0282 | **0.8169 (18.1x!)** |
| `BM-007-GPU-KERNELS` | 7 | 0.7003 (min 0.148) | 0.1708 | 4.1431 / 5.51 | 0.1517 | 2.1368 / 3.14 | 0.0078 / 0.1596 | **0.0429** (+21.9% vs C0!) | 0.0282 | 0.8754 |
| `BM-010-PRE-ELEMENTWISE` | 10 (pre) | 0.1271 | 0.1371 | 1.3722 / 16.63 | 0.1254 | 0.7693 / 8.72 | 0.0109 / 0.1384 | 0.0419 | 0.0294 | 0.2274 |
| **`BM-010-GPU-KERNELS`** | **10 (final)** | **0.1273** | **0.1374 (+7.7%)** | **1.4225 / 16.04 (min 1.3689)** | 0.1411 (min 0.1251) | **0.7727 / 8.69 (+25.0%)** | 0.0109 / **0.1385 (+15.2%)** | **0.0419 (+24.8%)** | 0.0294 | **0.2274 (22.8x!)** |

**Elementwise (`M=128`, Qwen3.6 shapes):** `res_add_128x5120`: `0.0046 ms` (`862.62 GB/s`) -> **`0.0023 ms` (`1709.04 GB/s`, `2.00x`)**; `swiglu_128x17408`: `0.0291 ms` (`460.09 GB/s`) -> **`0.0138 ms` (`968.29 GB/s`, `2.11x`)**. `BM-010-BENCH-GPU` (`32x4096`): median `0.1721 ms` / `6.2375 TFLOP/s` (min `0.1506 ms` / `7.1306 TFLOP/s`, `d2d=361.75 GB/s`).

*Note on `BM-001-GPU-KERNELS` environment shift:* External desktop graphics load (`RuneLite.AppImage` @ 74–88% SM util, `14,276 MiB` free VRAM) started prior to Cycle 1 measurement, shifting `sample_v248320` (`5.19 -> 12.03 ms`) and `d2d_copy` (`370.6 -> 225.7 GB/s`). All Cycle 1+ `contended_graphics` runs compare within the same `env_state`.

## 3. CPU & Runtime Subsystems (`autotune run --mode quick --domain text serving tools runtime --dry-run --json`)

| Benchmark ID | Cycle | Tokenizer (us) | Grammar (us) | Prefix Cache (us) | Tools Search (us) | Citations (us) | Quantize 24T / 1T (us) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `BM-000-CPU-SUBSYSTEMS` | 0 | 55.19 | 2.06 | 104.89 | 1760.82 | 14.15 | 1028.76 / 8497.68 |
| `BM-008-CPU-TOOLS` | 8 | - | - | - | - | - | **436.64 / 2168.59** (`2.36x` MT, `3.92x` 1T) |
| `BM-009-CPU-SUBSYSTEMS` | 9 | **54.56** | 2.10 | **89.78** (min 75.48) | **382.18** (**4.61x!**) | **11.47** (+23.4%) | - |
| `BM-010-CPU-SUBSYSTEMS` | 10 | **54.82** | 2.13 | **73.19** (+43.3%!) | **381.91** (**4.61x!**) | **11.41** (+24.0%) | **441.62 (`2.33x` MT, min 381.89)** |
