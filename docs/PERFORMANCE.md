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

## End-to-End Inference (`SoftMaxRD/Qwen3.5-0.8B-Kurdish-Sorani`, RTX 5060 Ti)

Pure native Rust `infernix-tools convert-safetensors` (`515` tensors + `5` resources, `1.60 GiB` `.infernix` v3) after enabling reusable `ForwardScratch`, fused `linear_add` (+ `linear_swiglu` on contiguous pairs), and live quantized KV kernels:

- **`infernix` (`--prompt "Hello" --max-new 32 --greedy`)**:
  - `bf16` (cold NVRTC JIT): `4.17 s` (`7.7 tok/s`); warmed `bf16`: `664.5 ms` (**`48.2 tok/s`**)
  - `fp8` (first quant KV JIT): `2.85 s` (`11.2 tok/s`)
  - `int8`: `360.9 ms` (**`88.7 tok/s`**) — bit-equivalent Python continuation to `bf16`
  - `bf16p`: `363.3 ms` (**`88.1 tok/s`**) — identical output to `bf16`
  - `nvfp4`: `373.8 ms` (**`85.6 tok/s`**)
  - `k4v2`: `374.5 ms` (**`85.4 tok/s`**)
  - `k8v4`: `383.0 ms` (**`83.5 tok/s`**)
  - `vq2`: `386.5 ms` (**`82.8 tok/s`**)
- **`infernix-perplexity` (`294` scored tokens, `--context 128 --stride 64`)**:
  - `--kv-dtype bf16`: `mean_nll=5.156098`, `perplexity=173.486111`, `1.59 s`
  - `--kv-dtype fp8`: `mean_nll=5.152322`, `perplexity=172.832342`, `1.37 s`

## TTFT, Prefill, Decode TPS & Throughput (`Qwen/Qwen3.5-4B`, `infernix-tools bench-infer`)

Measured on `NVIDIA GeForce RTX 5060 Ti` (`sm_120a`, 16 GiB VRAM) using `target/release/infernix-tools bench-infer` (`allow_prefix_reuse=false`, greedy `temp=0`, `ignore_eos=true`, explicit warmup `1` iteration) against natively converted `Qwen/Qwen3.5-4B` v3 artifacts (32 layers, `H=2560`, `IR=9216`, `head_dim=256`):

| Variant | Weights | Prompt / New / Conc / KV | TTFT (ms) | Prefill (tok/s) | Decode TPS (tok/s/req) | TPOT (ms/tok) | Agg Output (tok/s) | Total E2E (tok/s) |
|---|---|---|---|---|---|---|---|---|
| `bf16` | `8658 MiB` | `32 / 64 / 1 / bf16` | `526.55` | `60.8` | `31.02` | `32.23` | `25.03` | `37.5` |
| `bf16` | `8658 MiB` | `128 / 64 / 1 / bf16` | `1998.91` | `64.0` | `29.82` | `33.53` | `15.57` | `46.7` |
| `bf16` | `8658 MiB` | `512 / 64 / 1 / bf16` | `7854.45` | `65.2` | `25.71` | `38.90` | `6.21` | `55.9` |
| `bf16` | `8658 MiB` | `128 / 64 / 1 / fp8` | `2007.03` | `63.8` | `25.80` | `38.75` | `14.39` | `43.2` |
| `bf16` | `8658 MiB` | `128 / 64 / 1 / int8` | `2001.07` | `64.0` | `30.56` | `32.72` | `15.75` | `47.3` |
| `bf16` | `8658 MiB` | `128 / 64 / 1 / nvfp4` | `2016.36` | `63.5` | `27.23` | `36.72` | `14.78` | `44.3` |
| `bf16` | `8658 MiB` | `128 / 64 / 2 / fp8` | `3029.63` | `47.7` | `11.08` | `92.97` | `14.37` | `43.1` |
| `bf16` | `8658 MiB` | `128 / 64 / 4 / fp8` | `5111.49` | `32.9` | `5.17` | `199.81` | `14.38` | `43.1` |
| `fp8` | `4941 MiB` | `128 / 64 / 1 / fp8` | `3198.70` | `40.0` | `17.38` | `57.53` | `9.38` | `28.1` |
| `fp8` | `4941 MiB` | `128 / 64 / 4 / fp8` | `8122.16` | `20.7` | `3.44` | `301.69` | `9.38` | `28.2` |
| `q4` | `3195 MiB` | `128 / 64 / 1 / fp8` | `2232.64` | `57.3` | `22.66` | `44.12` | `12.77` | `38.3` |
| `q4` | `3195 MiB` | `128 / 64 / 4 / fp8` | `5703.26` | `29.5` | `4.56` | `226.34` | `12.75` | `38.3` |
| `nvfp4` | `3317 MiB` | `128 / 64 / 1 / fp8` | `5875.50` | `21.8` | `8.51` | `117.46` | `4.82` | `14.5` |
| `nvfp4` | `3317 MiB` | `128 / 64 / 4 / fp8` | `14987.60` | `11.2` | `1.72` | `600.37` | `4.82` | `14.5` |

*Conversion timings (`target/release/infernix-tools convert-safetensors` multi-threaded + binary-searched E4M3FN): `fp8` `31.04s`, `q4` `21.20s`, `nvfp4` `23.76s`.*

## Synthetic End-to-End Inference (`target/release/infernix`)

- Model: Synthetic `Qwen3_5ForCausalLM` v3 (2 layers: 1x `linear_attention` GDN + 1x `full_attention`, `hidden_size=16`, `vocab_size=32`, BF16)
- Prompt/Options: `--prompt "benchmark" --max-new 32 --greedy --max-context 256 --kv-capacity 256` (`prompt=9`, `cached=0`, `completion=32`, `finish=Length`)
- Greedy baseline: **`136.5 ms`** (**`234.4 tok/s`**)
- With `--spec auto` (lossless N-gram suffix speculative decoding; identical 32 output token IDs): **`83.9 ms`** (**`381.6 tok/s`**, **`1.63x`** speedup)

## Original C++20/CUDA 13.4 Reference Build & Head-to-Head Probe

Out-of-tree C++ reference build (`cmake -S <REF> -B /home/davidjackson/.cache/ref-cpp-build -G Ninja`) with user-space CUDA Toolkit `13.4.3` (`nvcc V13.4.92`), GCC `16.2.1`, and staged Fedora 44 `-devel` headers (`libavformat`, `libavcodec`, `libavutil`, `libswscale`, `libswresample`, `libjpeg-turbo`, system `libcurl`) **succeeded cleanly**: `858/858` Ninja targets compiled with `0` warnings / `0` errors in `13:42.47` (`build id: 262596f`).

1. **Pure-Rust `.infernix` interoperability with C++ `<REF>`**: Comparing Rust `model.infernix` (`515` tensors, `uses: 0`) against `<REF>` `tools.convert` `ref_model.infernix` (`253` objects, `363` bindings, `229` uses) showed all `183` unfused text bindings matched byte-for-byte, while C++ runtime planning requires `Use` directory records and fused parent tensors (`missing Use text/output_head@text/final_hidden`).
2. **C++ `<REF>` architectural check on `Qwen3.5-0.8B` (`H=1024`)**: Even with `<REF>`'s own `ref_model.infernix`, C++ `infernix`, `infernix-perplexity`, and `infernix-certify` loaded `1.88 GiB` (`441–473 ms`, `3.96–4.25 GiB/s`) and aborted at frontend initialization (`error: text/layers/0: input projection: unsupported logical projection geometry`). `<REF>/src/ops/weight_input.cpp:172-203` hardcodes only three Qwen3.5 geometries (`H=5120` 27B, `H=2048` 35B-A3B, `H=3072` 122B-A10B), whereas the Rust runtime executes `H=1024` natively.
3. **Multi-GB checkpoints (`27B`/`35B-A3B`)**: Side-by-side C++ vs. Rust timing at `H=2048`/`5120` was not measured because no multi-GB checkpoints are staged locally.
