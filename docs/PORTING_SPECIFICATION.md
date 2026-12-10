# Infernix Native Rust Porting Specification

> **[ARCHIVAL PHASE ZERO SPECIFICATION]**: Written during repository forensics prior to implementation (the final Rust workspace implements 6 executables, adding `infernix-tools`). See [ARCHITECTURE.md](ARCHITECTURE.md), [CLI.md](CLI.md), and [FEATURE_PARITY_MATRIX.md](FEATURE_PARITY_MATRIX.md) for current implemented state.

**Reference repository:** `https://github.com/Wallawalla47/Infernix`
**Reference commit:** `262596f6ea86d4e6615c42d1262d658280340991`
**Target workspace:** `/home/davidjackson/dreadnought`
**Objective:** Complete, genuine, native Rust reimplementation of Infernix (`C++20 / CUDA` -> `Rust / CUDA`) with functional equivalence, independent mathematical verification, strict `<= 500` lines per source file, and single-responsibility module boundaries.

---

## 1. System Overview and Scope

Infernix is a single-GPU, single-resident-model inference engine, server, supervisor launcher, and evaluation/conversion suite targeting NVIDIA Blackwell (`sm_120a`). Across `src/` (1,800 files, ~195k lines), `include/` (89 headers), `apps/` (133 files), `tools/` (211 files), `bench/` (209 files), `eval/` (145 files), and `tests/` (580 files), the system comprises five executables and supporting tooling:

1. **`infernix`** (`apps/cli`): Single-request CLI against a v3 `.infernix` / `.ninfer` artifact with stdout content streaming, stderr diagnostics/reasoning/stats, TOML config + CLI overrides, constrained decoding, thinking controls, and media inputs.
2. **`infernix-serve`** (`apps/serve`): Multi-lane HTTP server exposing OpenAI Chat Completions, OpenAI Responses API, Anthropic Messages API, `/v1/decide`, `/v1/score`, `/health`, `/metrics` (Prometheus + JSON), `/monitor`, `/slots`, and `/v1/models`.
3. **`infernix-launcher`** (`apps/launcher` + `src/launcher`): Separate supervisor process managing one `infernix-serve` child on loopback, proxying OpenAI/Anthropic requests, auto-switching models, downloading/scanning Hugging Face & local artifacts, managing API keys/routing/usage/chats, watchdog recovery, ablation runs (`tools/ablate`), and serving an embedded React 19/TypeScript WebUI.
4. **`infernix-perplexity`** (`apps/perplexity`): Offline `EnginePurpose::CausalScoring` evaluator computing sliding-window perplexity/NLL over text and chat corpora, supporting `--lossless` and `--reference`.
5. **`infernix-certify`** (`apps/certify`): IQS-2 numerical acceptance certifier measuring `reference`, `prefill`, and `decode` arms (with full logits capture and KLD vs llama.cpp/reference baselines).

---

## 2. Core Infrastructure & Memory Contracts (`src/core/`)

### 2.1 CUDA Device, Context, Streams, Events, VMM, and Graphs
- **Device & Context (`device.cu/.h`)**: Single-GPU selection (`--device`), context/stream/event lifecycle, `CUDA_CHECK` error taxonomy separating fatal context faults from recoverable `DeviceMemoryExhausted` (`cudaErrorMemoryAllocation`) and startup `GraphMemoryExhausted`. Synchronization mode controllable via `INFERNIX_CUDA_SYNC`.
- **Virtual Memory Management (`cuda_vmm.h`, `vmm_arena.cu`)**: `cuMemCreate` / `cuMemAddressReserve` / `cuMemMap` / `cuMemSetAccess` for elastic KV page pools (growing/shrinking backed pages in place without moving base pointers or page IDs) and evictable expert frame pools (`evictable_weight_pool.cu`).
- **CUDA Graphs (`decode_graph.cpp/.h`, `decode_graph_gate.cu`)**: Per-exact-batch-size `B` graph capture and update validation. Speculative steps capture paired **Forward** and **Finish** graphs so CPU constraint-mask preparation overlaps the target forward pass.
- **Programmatic Dependent Launch (`pdl.cuh`, `pdl_skew.cpp`)**: `cudaLaunchAttributeProgrammaticStreamSerialization` + `griddepcontrol.wait` (`enter()` / `enter_streaming()` / `trigger_dependents()`). Must include pre-wait read safety verification (equivalent to `tools/cuda_stack/check_pdl_wait.py`).
- **NVTX & Telemetry (`nvtx.h`, `gpu_telemetry.cpp`, `link_probe.cu`)**: PCIe bandwidth probing at startup (for context-cost and offload splits) and live VRAM/budget telemetry (`vram_budget.cpp`, `dxcore_adapter.cpp` on WSL2 / DXGI on Windows / CUDA driver mem info on Linux).

### 2.2 Host Memory, Direct I/O, and Topology
- **Pinned Host Memory & Workers (`host_memory.cpp`, `host_memory_worker.cpp`, `host_worker_pool.cpp`, `cpu_topology.cpp`, `io_priority.cpp`, `power_throttling.cpp`, `timer_resolution.cpp`)**: CPU topology-aware worker pools for CPU-served MoE misses (`cpu_rate_reference.cpp` startup calibration), pinned host staging/arenas, and `RamMonitor` dynamic shrink/grow under `--ram-resize auto` (respecting `--ram-free-mib`, default 4 GiB).
- **Direct Storage (`read_only_file_*.cpp`, `direct_read_queue.cpp`, `direct_scratch_file.cpp`)**: Unbuffered `O_DIRECT` (POSIX) / `FILE_FLAG_NO_BUFFERING` (Win32) 4 KiB-aligned async/queued reads for SSD expert tiers, `.ngram` PLE volumes, and SSD prefix-cache scratch files.

### 2.3 Tensors, Layouts, and Weight Views
- **DTypes (`dtype.h`)**: `BF16`, `FP32`, `I32`, `U8`, `I64`, `I8`, `FP16`, `FP8_E4M3FN`.
- **Tensor (`tensor.h/.cpp`, `layout.h/.cpp`)**: 4D shape `ne[4]` and byte strides `nb[4]`, contiguous checks, non-owning `view`, `reshape`, `slice`, `permute`.
- **Weight (`weight.h`, `weight_view.cpp`)**: Encapsulates all 28 `QType` codes (26 persistent + `BF16_P12` load-time packed + `GGML_Q8_0` PLE row format) and 16 `QuantLayout` descriptors, carrying `qdata`, `qhigh`, `scales`, `escapes`, `weight_scale_divisor`, `weight_multiplier`, and `input_scale`.

---

## 3. Artifact Container v3 & External Adapters (`src/artifact/`)

### 3.1 Binary Framing (`framing.h`, `reader.cpp`, `file_io.cpp`)
- **Entry file** (`.infernix` or `.ninfer`): 32-byte header `[magic: "NINFER\0\x03" (8B) | json_bytes: u64 LE (8B) | artifact_id: [u8; 16] (16B)]`, followed by UTF-8 JSON at `[32, 32+json_bytes)`, zero-padded to `align_up(32+json_bytes, 4096)`, then logical payload segment 0.
- **Continuation volumes** (`<entry>.part-0001`, default 32 GB decimal shard limit): 32-byte header `[magic: "NINPRT\0\x03" (8B) | part_index: u64 LE (8B) | artifact_id: [u8; 16] (16B)]`, zero-padded to 4096, then logical payload segment `part_index`.
- **Logical payload mapping**: Objects (`tensor` 256B/4096B aligned, `resource` 1B aligned `raw_bytes_v1`) are ordered by non-overlapping offset in unified `[0, sum(payload_bytes))` address space and may span shard boundaries.
- **Directory JSON (`schema.cpp`)**: `components` (`text`, `vision`, `mtp`, `dflash`, `dflash2`, `dspark`, `dspine`, plus `proposal`), `objects`, `bindings` (whole `object` or ordered `parts` `[begin, end)` in logical element coords), `uses` (`parameter`, `input`, `activation_policy` in `{A16Only, AllowA8, AllowA4}`, `auxiliaries`), `files`, `metadata`, `provenance`.
- **Companion & Standalone Artifacts**: Companion (`dflash2` with `"target": "text"` and `target_config` validation) and standalone (`dspine` without target).
- **Load-time Materialization (`materializer.cpp`, `binder.cpp`)**: Deduplicates resident objects by ID; keeps disabled components non-resident; packs BF16 -> `BF16_P12` or Q8 -> `Q8Tiles16` at load when requested/selected.

### 3.2 External Adapters & Sidecars
- **PEFT LoRA (`peft_lora.cpp`, `safetensors.cpp`)**: Reads HF `adapter_config.json` + `adapter_model.safetensors`, supports `rsLoRA`, rank up to 128, target module mapping, and merges with loop adapter low-rank updates.
- **Ablation Sidecar (`ablate_sidecar.cpp`)**: Reads `ablate-direction-v3` `.safetensors` (direction vector, per-layer alpha tables, optional refusal gate weights & thresholds for `--dynamic-ablation`).
- **Loop Adapter**: Reads `ckpt_*.safetensors` + `ckpt_*.json` (v1 & v3 layouts) defining core loop bounds `[core_begin, core_end)`, `passes`, entry/mixer ranks, gate slots, and per-pass low-rank updates.

---

## 4. Numerical Formats & Storage Layouts

### 4.1 26 Persistent Tensor Formats + 2 Load/Runtime Weight Formats
- **Direct scalar**: `bf16`, `fp32`, `int32`.
- **Grouped signed-int (`row_split_k128_v1`)**: `q2_g64_fp16`, `q4_g64_fp16`, `q5_g64_fp16`, `q6_g64_fp16`, `q8_g32_fp16`.
- **Block-scaled FP4**: `nvfp4` (E2M1, G16 E4M3FN, FP32 divisor `d_w`), `nvfp4_mul` (FP32 multiplier `weight_scale_2`).
- **Scaled FP8**: `fp8_e4m3fn_row_bf16`, `fp8_e4m3fn_row_f32` (`row_scale_v1`), `fp8_e4m3fn_b128` (`fp8_expert_b128_v1`), `fp8_e4m3fn_g32_e8m0` MXFP8 (`g32_scale_rows16_v1` & `mxfp8_expert_rg16_v1`).
- **GGUF verbatim (`ggml_*`)**: `ggml_q2_0`, `ggml_q5_0`, `ggml_q4_k`, `ggml_q5_k`, `ggml_q6_k`, `ggml_iq2_xxs`, `ggml_iq2_xs`, `ggml_iq2_s`, `ggml_iq3_xxs`, `ggml_iq3_s`, `ggml_iq4_xs`, `ggml_iq4_nl`, plus `ggml_q8_0` (PLE `.ngram` row format).
- **Load-time only**: `bf16_p12` (`P12Rows`: 8-bit sign+mantissa, 4-bit exponent offset + escape list), `q8_tiles16` (`Q8Tiles16` for Inkling 2 DMMA).

### 4.2 8 KV Cache Profiles (`include/infernix/kv_format.h`)
All growing pools use `P = 64` tokens/page, page-major `[X, P, H, N_phys]` (Main/MTP) or head-major `[X, P, N_phys, H]` (DFlash Full):
1. `bf16` (K BF16, V FP16; or V BF16 on `--lossless`)
2. `bf16p` (`Bf16Packed`: lossless 12-bit + 8B side record/row, 784 B vs 1024 B/tok/head at D=256)
3. `int8` (`Int8Group64`: 8-bit codes, G64 scales)
4. `fp8` (`Fp8E4M3Row256`: E4M3 codes, row scale)
5. `nvfp4` (`Nvfp4Group16`: E2M1 codes, G16 E4M3 scales)
6. `k8v4` (`Fp8KeyNvfp4Value`: asymmetric FP8 K + NVFP4 V)
7. `vq2` (`Vq2`: Hadamard H256 rotation + 2-bit 8-dim trained codebook + FP16 scale + exact INT8 recent-768 window)
8. `k4v2` (`Q4KeyVq2Value`: Hadamard H256 + 4-bit Lloyd-Max K + VQ2 V + exact INT8 recent-768 window)

---

## 5. Mathematical Operations (`include/infernix/ops/` — 86 Contract Headers)

Ops are divided into closed semantic families (`wrapper` -> `launcher` -> `kernel`) covering:
- **Linear & Fused Linear**: `linear`, `linear_add`, `linear_pair`, `linear_swiglu`, `linear_topk`, `attn_input_proj`, `gdn_input_proj`, `gdn_gating_proj`, `projection_fp32`, `ggml_linear`, `rg16_linear`, `screened_head` (2-bit screened top-k/greedy LM head), `bf16_p12`, `q8_encode`, `q8_g32`. Includes non-RDC SM120 warp-specialized `setmaxnreg` kernels (`nvfp4`, `f16acc`, `q8-dual-int8`).
- **Attention & KV**: `softmax_attention` (causal GQA, non-causal DFlash, tree-masked verification), `sliding_window_attention` (Inkling 2 relative bias + sink + causal/sliding), `qsa` (Qwen4 sparse indexer pooling, top-k radix selection, sparse attention), `kv_cache_append`, `context_kv_materialize`, `prepare_ragged_prefix`, `prepare_masked_block`.
- **Recurrent / Conv / Normalization / Misc**: `gated_delta_net` (chunked prefill, decode recurrence, TreeWY closed-form & depth-first tree walk), `gdn_replay`, `causal_conv1d_silu`, `dynamic_grouped_conv`, `kimi_delta_attention`, `hyper_connection`, `ple`, `rmsnorm`, `rmsnorm_rope`, `rmsnorm_pack_tail`, `gated_rmsnorm`, `layer_norm`, `l2norm`, `rope`, `embedding`, `ggml_rows`, `ggml_encode`, `silu_mul`, `sigmoid_mul`, `gelu`, `residual_add`, `add_bias`, `cast`, `scalar`, `scatter`, `rows`, `position`, `state_codec`, `vision_pos_embed`.
- **MoE**: `sparse_moe` (resident Qwen3.5), `resident_moe` (resident Qwen4), `offloaded_sparse_moe` (GPU + CPU expert team + staging), `w4a4_sparse_moe` (Inkling 2 four-over-six NVFP4 + MXFP8).
- **Speculative & Sampling**: `speculative_round`, `speculative_tree`, `candidate_selector`, `mtp_pack`, `mtp_round`, `dspine`, `sampling` (Gumbel-max, rejection, top-k/top-p/min-p, penalties), `argmax`, `top_logprobs`, `target_logprobs`, `token_constraint`.
- **Adapters & Lossless**: `lora`, `lora_term_add`, `loop`, `direction_cut`, `inkling2_*`, `lossless_*` (exact integer-grid / 352–608-bit accumulators, double/double-double transcendentals, optional stochastic-rounding noise twin via `lossless_noise_seed`).

---

## 6. Supported Model Architectures (`src/models/`)

1. **`qwen3_5` (`Qwen3_5ForCausalLM`, `Qwen3_5MoeForCausalLM`)**: Covers Qwen3.5/3.6/3.8 Dense (e.g. 27B) and MoE (e.g. 35B-A3B resident, 122B-A10B offloaded). Hybrid Gated DeltaNet + gated full attention, interleaved partial MRoPE, SwiGLU / routed+shared MoE, ViT Vision tower, MTP, DFlash, DFlash2, DSpine companion, LoRA, Loop adapter, ablation/dynamic-ablation.
2. **`qwen4` (`Qwen4ExpForCausalLM`, `Qwen4MoeForCausalLM`)**: Covers Qwen3.8-Flash-Next (offloaded experts + PLE `.ngram` volume) and Qwen4-35B-A3B (resident NVFP4 or offloaded FP8 experts + PLE). Adds 4-stream Hyper-Connections, PLE dilated conv + n-gram hashing, QSA indexed sparse attention, MTP, DFlash2 (with `StreamMean` vs `MixerInput` tap), Loop adapter (stacked entry/mixers), LoRA, Vision, ablation/dynamic-ablation.
3. **`inkling2` (`Inkling2LoopForCausalLM`)**: Looped 24-layer / 48-visit architecture (prelude 0–5, core 6–17 x3 with message gates, coda 18–23), Block Attention Residuals, static & dynamic short convs, relative-bias + sink sliding/full attention, 128-expert NVFP4/MXFP8 MoE with softcaps (4/25) and logit softcap (30), ViT Vision (no video), DSpark drafter + DFlash2 companion, LoRA, ablation/dynamic-ablation.

---

## 7. Runtime, Scheduling, Prefix Cache, and Speculation (`src/runtime/`)

- **Engine & EngineHost**: Single-GPU `Engine` (`1..8` lanes), optional `EngineHost` carrying idle `HostSlotPool` chunks, settled CPU expert rates, and `ModelShelf` device weights across restarts. `Engine::plan()` performs full option + memory sizing without loading weights.
- **Scheduler**: Bounded FIFO wait queue (`max_pending_requests`, `pending_timeout_ms`) with finite bypass (`<= C`), `/v1/decide` priority queueing + optional `decision_lanes`, aged least-remaining prefill order, prefill groups (multi-lane prompt coalescing), 30s service-turn preemption under KV pressure, and exact Replay recovery.
- **Hybrid Prefix Cache (`prefix_cache/`)**: Content-addressed 64-token radix block tree (`xxh3_64` lookup + exact token/media-key verification), sparse `StateImage` taps (exact + flexible ladder) & endpoints, Device LRU + unified pinned Host slab pool (GDSF + dead-KV + superseded eviction), queue holds, 30s tool-call holds, idle-time `next_turn_prefill`, optional persistent save/load file (`--prefix-cache-file`) with abandon control, and optional unbuffered SSD tier (`--ssd-context-gib`, hourly write budget, lossless image codec).
- **Speculative Decoding**: Mutual-exclusion backends (`mtp`, `dflash`, `dflash2`, `dspark`, `dspine`, `auto`), `--lm-head-draft`, `--spec-min-p`, calibrated `--draft-tokens auto`, optional n-gram copy proposer (`--ngram-draft-tokens`, request/session archive), and tree verification (`--draft-tree-nodes`, `--draft-tree-paths`, `--ngram-tree-nodes`, `univer-trees`, `gdn-tree-closed-form`).
- **47 Fast Paths (`FastPath`)**: Explicit bitmask/list controlling request-invariant (`--reproducible`) vs request-coupling routes, geometry-qualified defaults, `--fast-path` candidate opt-in, and `--no-fast-path` exclusions.

---

## 8. Text, Media, Serving, CLI, and Launcher

- **Text (`src/text/`)**: Hand-written BPE tokenizers (`Qwen`, `Qwen4` tiktoken `ignore_merges`, `Inkling`), Jinja2 chat templates (`llama-jinja` semantics + source-coordinate tracking + role lowering), GBNF/Regex/JSON/JSON-Schema/Choice constrained grammar compiler/matcher (`xgrammar` semantics + shared per-vocab grammar cache), tool-call parser (strict & tolerant), reasoning loop guard, thinking budget suffix injection, citations.
- **Media (`src/media/`)**: FFmpeg video/frame extraction, `libjpeg-turbo` & PNG decoding, Pillow-compatible image resizing, optional PDFium PDF rasterization, single-flight bounded media preprocess cache (`media_cache_bytes`, `media_live_bytes`), and `libcurl`-equivalent HTTP(S)/data-URI/local media acquisition (`src/product/media_acquire/`).
- **Serving (`src/serve/`)**: All OpenAI (`/v1/chat/completions`, `/v1/responses` + `input_tokens`, `GET /{id}`, `DELETE /{id}`, `/{id}/input_items`, WebSocket `426` hint), Anthropic (`/v1/messages`, `/v1/messages/count_tokens`, tool search), `/v1/decide` (alias `/v1/systemone`), `/v1/score`, `/v1/models`, `/health`, `/metrics`, `/monitor`, `/slots`, doubled `/v1/v1/...` prefix, SSE streaming, tool-loop guard, reasoning store, bearer API key auth, CORS, and terminal live stats panel (`console_stats`).
- **Launcher (`src/launcher/`, `apps/launcher/web/`)**: Supervises `infernix-serve` child (death-with-parent via `PR_SET_PDEATHSIG` on Linux / Job Object on Windows), HTTP proxy with keep-alive and model auto-switching, watchdog, library scanner, HF Hub downloader with resume & SHA-256, API keys, model routing, usage/chat persistence, system telemetry (`hwmon`, NVML/sysfs, RAM), ablation orchestration (`tools/ablate`), self-update, and embedded Vite/React/TS WebUI.

---

## 9. Local Environment Findings & Hardware Delta

| Dimension | Upstream Reference Target | Local Verification Environment |
|---|---|---|
| OS | Windows 11 & Linux (Ubuntu/GCC 13) | Linux Fedora 44 x86_64 (Kernel 7.3.6, 24 threads, 31 GiB RAM) |
| GPU | NVIDIA GeForce RTX 5090 (`sm_120a`, 32 GB) | NVIDIA GeForce RTX 5060 Ti (`sm_120`, 16 GiB VRAM) |
| CUDA Driver / UMD | >= 13.4 | Driver `620.73.04`, CUDA UMD `13.5` (`cuDriverGetVersion = 13050`) |
| CUDA Compiler / NVRTC | `nvcc >= 13.4` (`-arch=sm_120a`) | `nvcc 12.9.86` (rejects GCC 16 `libstdc++` headers), `clang++ 22.1.8` & `libnvrtc.so.12.9.86` **both compile `sm_120a` PTX cleanly** |

**Implications for the Rust Implementation:**
1. Kernel compilation in `build.rs` / runtime cannot invoke `nvcc 12.9` against host GCC 16 headers; we will compile `.cu` device kernels to PTX/cubin via `clang++ -x cuda --cuda-device-only --cuda-gpu-arch=sm_120a` and/or `libnvrtc` (`sm_120a`), with `nvcc >= 13.4` supported when present on compatible hosts.
2. Every CUDA 12.9-compiled `sm_120a` kernel must be verified directly on the RTX 5060 Ti against independent mathematical oracles (noting upstream's CUDA 13.2 miscompile warning).
3. Because the local GPU has 16 GiB VRAM and 31 GiB system RAM, synthetic/small-shape numerical tests and real artifacts fitting within 16 GiB VRAM can be executed locally, while >16 GiB VRAM models (e.g., 27B/35B resident or 122B offloaded) will be noted as hardware-capacity-limited for full-artifact execution on this workstation unless sharded/offloaded fits.
