# Infernix Feature Parity Matrix

**Reference Commit:** `262596f6ea86d4e6615c42d1262d658280340991`
**Allowed Statuses ([AGENTS.md](../AGENTS.md) §3):** `NOT INSPECTED` | `ANALYZED` | `PLANNED` | `IN PROGRESS` | `IMPLEMENTED` | `TESTED` | `VERIFIED` | `BLOCKED` | `INCOMPLETE`

---

## 1. Core CUDA, Memory, Storage & Tensor Primitives

| ID | Capability | Reference Source | Status | Notes |
|---|---|---|---|---|
| CORE-01 | CUDA device discovery, context, streams, events, `DeviceMemoryExhausted` vs fatal error taxonomy | `src/core/device.cu/.h`, `cuda_diagnostics.h` | TESTED | Real RTX 5060 Ti `sm_120`, H2D/D2D/D2H, NVRTC `sm_120a` verified |
| CORE-02 | CUDA VMM (`cuMemCreate` / `cuMemAddressReserve` / `cuMemMap`) elastic arenas & evictable pools | `src/core/cuda_vmm.h`, `vmm_arena.cu`, `evictable_weight_pool.cu` | TESTED | Per-granule `VmmArena` grow/shrink + GPU execution tested in `cuda_hardware` |
| CORE-03 | Linear GPU arena allocator & staging buffers | `src/core/arena.cu/.h`, `tma_descriptor_staging.cuh` | TESTED | `DeviceArena` & zeroed `PinnedHostBuffer` tested on GPU |
| CORE-04 | CUDA Graph capture, update validation, paired Forward/Finish graphs | `src/core/decode_graph.cpp/.h`, `decode_graph_gate.cu` | TESTED | `CudaGraph` capture/instantiate/launch tested on GPU |
| CORE-05 | Programmatic Dependent Launch (PDL) & skew debug mode | `src/core/pdl.cuh`, `pdl_skew.cpp` | ANALYZED | Pre-wait read safety contract analyzed |
| CORE-06 | Pinned host memory, `HostContextArena`, `HostKvArena`, CPU topology & worker pools | `src/core/host_memory*.cpp`, `host_worker_pool.cpp`, `cpu_topology.cpp` | TESTED | `PinnedHostBuffer`, `cpu_count`, and Linux `/proc` + Windows `GlobalMemoryStatusEx` `host_memory_snapshot` tested |
| CORE-07 | Direct unbuffered I/O (`O_DIRECT` / Win32) read queue & scratch file | `src/core/read_only_file_*.cpp`, `direct_read_queue.cpp`, `direct_scratch_file.cpp` | TESTED | Dual `#[cfg(unix)]` (`direct_io_unix.rs`) & `#[cfg(windows)]` (`direct_io_win.rs`: `FILE_FLAG_NO_BUFFERING` + `FileExt::{seek_read,seek_write}`) implementations pass `cargo check --workspace --target x86_64-pc-windows-gnu` and Linux disk tests |
| CORE-08 | VRAM budget & OS telemetry (NVML/CUDA mem info, DXGI/DXCore, PCIe link probe) | `src/core/vram_budget.cpp`, `gpu_telemetry.cpp`, `link_probe.cu`, `dxcore_adapter.cpp` | TESTED | `query_vram_budget`, `spill_shortfall`, and `Engine::plan` live GPU VRAM sizing tested |
| CORE-09 | `DType`, `Tensor`, `Layout`, `Weight`, `WeightView`, `xxh64`/`xxh3_64` content hashing | `src/core/dtype.*`, `tensor.*`, `layout.*`, `weight.h`, `weight_view.*`, `content_hash.*` | TESTED | `WeightGeometry` validated against `artifact-container.md §12.3` |
| CORE-10 | Paged KV container (`P=64`), cyclic KV cache, linear attention state, GDN replay records, block/batch copy | `src/core/paged_kv_*.cpp/.h`, `cyclic_kv_cache.*`, `linear_attention_state.*`, `gdn_replay_records.*`, `block_copy.cu`, `copy_batch.cpp` | TESTED | `PagedKvPool` (`P=64` elastic), all 8 storage layouts, and runtime GDN/KV state capture/rollback tested on GPU |

## 2. Artifact Container v3 & Adapters

| ID | Capability | Reference Source | Status | Notes |
|---|---|---|---|---|
| ART-01 | v3 binary framing (`NINFER\0\x03`, `NINPRT\0\x03`), 32 GB sharding, logical payload range reads | `src/artifact/framing.h`, `reader.cpp`, `file_io.cpp` | TESTED | Single-file, sharded `ArtifactReader`/`ArtifactWriter` & v2/corrupt rejections tested |
| ART-02 | Strict JSON directory parser (`components`, `objects`, `bindings`, `uses`, `files`, `metadata`, `provenance`) | `src/artifact/schema.cpp`, `binder.cpp` | TESTED | Duplicate-key rejection & reference `artifact-v3-*.json` examples validated |
| ART-03 | Format & layout registry (26 persistent formats, 14 persistent layouts + `raw_bytes_v1`) | `src/artifact/formats.cpp`, `layouts.cpp` | TESTED | Exact byte-size and alignment validation via `describe_tensor` tested |
| ART-04 | Object deduplicated materializer & view builder | `src/artifact/materializer.cpp`, `views.cpp` | ANALYZED | Skips disabled components |
| ART-05 | Safetensors reader & PEFT LoRA adapter parser (`adapter_config.json` + `adapter_model.safetensors`) | `src/artifact/safetensors.cpp`, `peft_lora.cpp` | TESTED | Supports rsLoRA, `rank_pattern`/`alpha_pattern`, and strict feature refusals |
| ART-06 | Ablation sidecar v3 (`ablate-direction-v3` `.safetensors`, per-layer alphas, optional gate) | `src/artifact/ablate_sidecar.cpp` | TESTED | Unit-norm direction/gate checks & FP64 gate scoring tested |

## 3. Numerical Formats & KV Codecs

| ID | Capability | Reference Source | Status | Notes |
|---|---|---|---|---|
| FMT-01 | Direct scalar formats (`bf16`, `fp32`, `int32`) | `src/artifact/formats.cpp`, `docs/maintainer/tensor-formats.md` | TESTED | Exact `f64` reference decoding & schema checks tested |
| FMT-02 | Row-split grouped int formats (`q2_g64_fp16`, `q4_g64_fp16`, `q5_g64_fp16`, `q6_g64_fp16`, `q8_g32_fp16`) | `src/core/weight.h`, `row_split_k128_v1` | TESTED | Bit-exact CPU `f64` decoders & geometries tested |
| FMT-03 | NVFP4 (`nvfp4`, `nvfp4_mul`) in `block_scale_k16_m128x4_v1`, `nvfp4_rg16_v1`, `nvfp4_expert_rg16_v1` | `src/core/weight.h`, `docs/maintainer/storage-layouts.md` | TESTED | Swizzle/unswizzle, Rg16 quad packing & `weight_scale_2` tested |
| FMT-04 | Scaled FP8 (`fp8_e4m3fn_row_bf16`, `fp8_e4m3fn_row_f32`, `fp8_e4m3fn_b128`, `fp8_e4m3fn_g32_e8m0` MXFP8) | `src/core/weight.h`, `row_scale_v1`, `g32_scale_rows16_v1`, `fp8_expert_b128_v1`, `mxfp8_expert_rg16_v1` | TESTED | Row/tile/MXFP8 fragment decoders & UE8M0 `[3, 246]` checks tested |
| FMT-05 | 12 GGUF formats + `ggml_q8_0` (`ggml_rows_v1`, `ggml_tiles16_v1`, 3 expert bank layouts) | `src/core/ggml_format.h`, `src/ops/ggml/` | TESTED | Exact GGUF block geometry & all 13 GGML GPU Ops (`ggml_linear_bf16`, `ggml_embed_bf16`) verified on RTX 5060 Ti vs FP64 oracle |
| FMT-06 | Load-time packed `bf16_p12` (`P12Rows`) & `q8_tiles16` (`Q8Tiles16`) | `src/models/bf16_packing.cpp`, `include/infernix/ops/bf16_p12.h`, `q8_g32.h` | TESTED | `bf16_p12_geometry` & `Q8Tiles16` offset math verified alongside PTX `mma.sync` kernels |
| FMT-07 | 8 KV cache storage profiles (`bf16`, `bf16p`, `int8`, `fp8`, `nvfp4`, `k8v4`, `vq2`, `k4v2`) | `include/infernix/kv_format.h`, `src/ops/kv_cache/` | TESTED | All 8 token-head sizes AND GPU append + paged softmax attention verified on `sm_120a` vs FP64 oracle (`ops_kv_quant` 2/2) |

## 4. Mathematical Operations (`src/ops/`)

| ID | Capability | Reference Source | Status | Notes |
|---|---|---|---|---|
| OPS-01 | Elementwise, norm, RoPE, embedding, scalar, cast, scatter, rows, position, state_codec | `src/ops/{wrapper,launcher,kernel,rmsnorm_rope,rows}/` | TESTED | Elementwise, bias, SiLU/Sigmoid gates, GeLU, cast, embed, L2Norm, RMSNorm (4 epilogues), LayerNorm, RoPE 1D & MRoPE 3D tested on `sm_120a` vs `f64` oracle |
| OPS-02 | Dense linear, `linear_add`, `linear_pair`, `linear_swiglu`, `linear_topk`, `projection_fp32`, `rg16_linear`, `screened_head` | `src/ops/linear*/`, `projection_fp32/`, `screened_head/` | TESTED | `linear_tiled.cu` (`mma.sync` BF16 `M >= 8`, `20.98 TFLOP/s` at `M=32`), `linear_quant_tc.cu` (`linear_bf16_gemv_vec4` for `M < 8`, `linear_quant_tiled_tc` `mma.sync` across `Fp8Row`/`Fp8G32E8M0`/`RowSplit`/`Nvfp4`), and `linear_fused.cu` (`linear_add`/`linear_pair`/`linear_swiglu`) all verified on `sm_120a` vs FP64 oracle (`ops_linear_tc_and_fused`, `ops_linear_tiled`, `ops_linear_quantized`) |
| OPS-03 | Fused mixer projections (`attn_input_proj`, `gdn_input_proj`, `gdn_gating_proj`, `hyper_connection`, `ple`) | `src/ops/attn_input_proj/`, `gdn_*/`, `hyper_connection/`, `ple/` | TESTED | `mixer_proj.rs` + `mixer_ple.rs` + `mixer_proj.cu` implement all 5 GPU operators verified vs FP64 oracle (`ops_mixer_ggml_lossless`) |
| OPS-04 | Softmax attention, sliding-window relative-bias+sink attention, QSA indexer & sparse attention, KV append/materialize | `src/ops/softmax_attention/`, `qsa/`, `kv_cache/`, `context_kv_materialize/` | TESTED | `P=64` BF16 (`attention_kv.rs`) AND all 8 quantized `KvCacheStorage` profiles (`kv_quant.rs` + `kv_cache_quant.cu`: `bf16`, `int8`, `fp8`, `nvfp4`, `k8v4`, `vq2`, `k4v2`, `bf16p`) append + paged softmax attention verified on `sm_120a` vs FP64 oracle (`ops_kv_quant` 2/2) |
| OPS-05 | Gated DeltaNet, Kimi Delta Attention, causal conv1d SiLU, dynamic grouped conv, GDN replay/TreeWY | `src/ops/linear_attention/`, `dynamic_grouped_conv/`, `launcher/causal_conv1d.cu` | TESTED | `causal_conv1d_silu_bf16`, `gdn_gating_f32`, `gated_delta_rule_f32`, `dflash_conv_op_bf16` tested on `sm_120a` vs FP64 oracle |
| OPS-06 | Sparse MoE (resident Qwen3.5, resident Qwen4, offloaded GPU+CPU, Inkling 2 W4A4/MXFP8) | `src/ops/{sparse_moe,resident_moe,offloaded_sparse_moe,w4a4_sparse_moe}/` | TESTED | `moe_router_topk_f32` & `moe_weighted_combine_bf16` + per-expert dense/quantized linear paths tested on `sm_120a` |
| OPS-07 | GGML matrix & embedding Ops | `src/ops/ggml/` | TESTED | `ggml.rs` + `ggml_ops.cu` (`ggml_linear_bf16`, `ggml_embed_bf16`) verified across all 13 GGML block layouts (`Q8_0`, `Q5_0`, `Q2_0`, `IQ4_NL`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`) vs FP64 oracle (`ops_mixer_ggml_lossless`) |
| OPS-08 | Speculative tree builder, candidate selector, MTP pack/round, DSpark, DSpine, sampling, constraints | `src/ops/{speculative_tree,candidate_selector,dspine,inkling2}/`, `launcher/{sampling,token_constraint,target_logprobs,top_logprobs}.cu` | TESTED | `apply_token_mask_f32`, `argmax_f32`, `sample_logits_f32`, `drafter_kernels.cu` (`MTP`, `DFlash2`, `DSpark`, `DSpine`) verified vs FP64 (`drafter_gpu` 5/5) |
| OPS-09 | Runtime adapters: `lora`, `lora_term_add`, `loop`, `direction_cut` | `src/ops/{lora,direction_cut}/`, `wrapper/loop.cpp`, `launcher/loop.cu` | TESTED | `infernix-ops::adapters` (`lora_add_bf16`, `direction_cut_bf16`, `tanh_softcap`, `slice_2d`, `scatter_2d`) + `infernix-models::weights_loader` (HF PEFT + loop scale); GPU FP64 oracle verified |
| OPS-10 | Lossless route Ops & stochastic noise twin (`lossless_linear`, `lossless_attention`, `lossless_gated_delta_rule`) | `src/ops/lossless/` | TESTED | `lossless.rs` + `lossless_ops.cu` (`lossless_linear`, `lossless_attention`, `lossless_gated_delta_rule`) verified 0-ULP BF16 vs FP64 oracle & bit-identical across 3 GPU runs (`ops_mixer_ggml_lossless`) |

## 5. Model Architectures & Frontends (`src/models/`)

| ID | Capability | Reference Source | Status | Notes |
|---|---|---|---|---|
| MOD-01 | `qwen3_5` (`Qwen3_5ForCausalLM`, `Qwen3_5MoeForCausalLM`) — Dense 27B, MoE 35B-A3B, Offloaded 122B-A10B | `src/models/qwen3_5/` | TESTED | GPU FP64 oracle verified on synthetic v3 `.infernix` artifacts, all 8 quantized KV codecs + rollback (`quant_kv_and_fused_gpu` 2/2), AND pure-Rust native conversion + E2E RTX 5060 Ti execution on `SoftMaxRD/Qwen3.5-0.8B-Kurdish-Sorani` across all 8 `--kv-dtype` modes (`48.2–88.7 tok/s`, `fp8` NLL `5.1523` vs `bf16` `5.1561`); multi-GB MoE/offloaded & companion drafter checkpoints pending |
| MOD-02 | `qwen4` (`Qwen4ExpForCausalLM`, `Qwen4MoeForCausalLM`) — Flash-Next (offloaded) & Qwen4-35B-A3B (resident/offloaded) | `src/models/qwen4/` | TESTED | GPU FP64 oracle verified on synthetic v3 `.infernix` artifacts (HC, PLE+NgramHash, GDN+Attn+MoE, `qwen4_forward_with_taps`); Qwen4 `Mtp` explicitly returns `UnsupportedArchitecture` (target Qwen4 MTP uses HC/MoE); QSA indexer kernel path & multi-GB HF checkpoints pending |
| MOD-03 | `inkling2` (`Inkling2LoopForCausalLM`) — 24 layers / 48 visits looped MoE | `src/models/inkling2/` | TESTED | GPU FP64 oracle verified on synthetic v3 `.infernix` artifacts (Block attn residuals, pass msg gates, sink+window attn, softcap, `inkling2_forward_with_taps`); multi-GB HF checkpoints & host/SSD offload pending |
| MOD-04 | `ablate` refusal-cut & per-user-turn dynamic gate subsystem | `src/models/ablate/` | TESTED | `infernix-models::ablate` (gate scoring FP64, SplitMix64 `cut_extra`, sticky session LRU) + GPU `direction_cut_bf16` verified against CPU oracle |

## 6. Text & Media Processing (`src/text/`, `src/media/`, `src/product/media_acquire/`)

| ID | Capability | Reference Source | Status | Notes |
|---|---|---|---|---|
| TXT-01 | BPE Tokenizers (`Qwen`, `Qwen4` tiktoken `ignore_merges`, `Inkling` o200k-style) + Unicode NFC | `src/text/tokenizer.cpp`, `unicode.cpp` | TESTED | Implemented & tested in `crates/infernix-text` (`tokenizer`, `tokenizer_parse`, `tokenizer_bytes`) |
| TXT-02 | Jinja2 chat template engine with literal spans & source-coordinate tracking | `src/text/jinja.cpp`, `third_party/llama-jinja` | TESTED | Implemented in `crates/infernix-text::jinja` (`minijinja` + role lowering; literal spans verified) |
| TXT-03 | Constrained grammar engine (GBNF, Regex, JSON Object, JSON Schema, Choice, Tool Call grammars) | `src/text/grammar.cpp`, `json_schema.cpp`, `schema_composition.cpp`, `third_party/xgrammar` | TESTED | GBNF, Regex, JSON Object/Schema, Choice, ReasoningFraming & GrammarCache tested in `crates/infernix-text`; tool-call schema composition integrated in `infernix-serving` (`tool_calls.rs`, `prompt_bridge.rs`) |
| MED-01 | Image/video decoding & resizing (JPEG, PNG, FFmpeg, Pillow resize) & single-flight cache | `src/media/decode/`, `src/product/media_acquire/` | TESTED | `IFXRGB24`/PNG/JPEG/WebP/GIF/BMP, Keys `a=-0.5` resize, `spatial_patchify`, SSRF-guarded remote HTTP(S) single-flight fetch (`remote_fetch.rs`), & real `ffprobe`/`ffmpeg` video decode (`video.rs`) tested (`media_pipeline` 5/5, `media_remote_video` 2/2) |
| MED-02 | PDF rasterization via PDFium | `src/media/pdf/` | TESTED | Dynamic `libpdfium.so` (`#[cfg(unix)]`) & `pdfium.dll` (`#[cfg(windows)]`) FFI + `render_size` tested in `crates/infernix-media::pdf` |

## 7. Runtime, Scheduling, Prefix Cache & Speculation (`src/runtime/`)

| ID | Capability | Reference Source | Status | Notes |
|---|---|---|---|---|
| RUN-01 | Public `Engine`, `EngineHost` (`HostSlotPool`, `ModelShelf`, CPU rate cache), `Engine::plan()`, `CausalScoreCore` | `src/runtime/engine/` | TESTED | `infernix-runtime::engine` (`Engine::plan`, `Engine::start`, `submit`/`generate`, `score`, live VRAM/RAM readings, bounded queue, multi-lane GPU execution) verified on synthetic v3 `.infernix` artifacts (`sm_120a`) |
| RUN-02 | Bounded FIFO scheduler (1–8 lanes), finite bypass, `/v1/decide` priority + reserved lanes, prefill groups, 30s service turns, preemption + Replay | `src/runtime/engine/engine_core.h`, `scheduler.h` | TESTED | `infernix-runtime::scheduler` (`enqueue`, `passes_spent`, `free_lane`, `next_prefill`, `prefill_turn`, 30s service quantum, `preemption_victim`) verified end-to-end across 4-lane GPU & FIFO unit suites |
| RUN-03 | Hybrid prefix cache (`PrefixIndex`, `TapPlanner`, `CacheCostModel`, Host GDSF + dead-KV, queue/tool holds, `next_turn_prefill`, persistent file, SSD tier) | `src/runtime/prefix_cache/` | TESTED | `prefix_hash`, `prefix_index`, `prefix_persist` (XXH3 save/load/corrupt checks), `tap_planner`, + real GPU KV/GDN state capture/restore across Qwen3.5 & Inkling2 verified (`engine_gpu_e2e`); SSD async tier I/O loop awaits serving/large-checkpoint runs |
| RUN-04 | Offloaded expert cache controller (`ExpertCache`, `HostExpertTier`, `MultMissController`, `RoutePredictor`, `RamMonitor`, `VramMonitor`, expert stripe) | `src/runtime/expert_offload/` | TESTED | `expert_offload` (`ResidencyEntry`, `LfruPolicy`) + `expert_frames` (`FramePool`, `calibrate_mult_cost_params`, `LayerSkewController`) verified against reference equations; multi-GB host-to-GPU expert transfer daemon awaits real offloaded checkpoints |
| RUN-05 | Speculative controllers (auto drafter selection, `adaptive-mtp`, `adaptive-dflash`, `TreeWidthController`, n-gram archive/session, 47 `FastPath` flags) | `src/runtime/speculative/`, `include/infernix/types.h` | TESTED | All 47 `FastPath` flags, `DraftCalibration`, `NgramProposer`, + GPU `DrafterModel` (`Mtp` Qwen3.5, `DFlash2`, `DSpark`, `DSpine`) wired into `Engine` with target taps & GDN/KV/drafter snapshot rollback verified on synthetic fixtures (`drafter_gpu` 5/5, `engine_gpu_e2e`); vanilla `DFlash` & Qwen4 `Mtp` return `UnsupportedArchitecture`; multi-GB neural drafter checkpoints pending |

## 8. Serving, CLI, Launcher, Tools, Evaluation & Tests

| ID | Capability | Reference Source | Status | Notes |
|---|---|---|---|---|
| SRV-01 | OpenAI Chat Completions (`/v1/chat/completions`), OpenAI Responses (`/v1/responses*` + store + WS 426), Anthropic Messages (`/v1/messages*` + tool search) | `src/serve/openai_*`, `anthropic_*`, `http_server.cpp` | TESTED | `infernix-serving` Axum router (`/v1` + `/v1/v1` alias), auth, CORS, 400/413 validation, Responses store CRUD/cancel/real `Engine`-backed `compact` (`compact.rs`, `501` under `--causal-scoring`)/WS-426, OpenAI/Anthropic tool calls & SSE deltas, `ToolLoopGuard`, bounded NFA regex + Okapi BM25 tool search, and Anthropic citations verified (`http_api_gpu`, `tools_and_citations`, `tools_and_citations_http`, `compact_http_gpu`) |
| SRV-02 | Infernix & ops routes (`/v1/decide`, `/v1/score`, `/v1/models*`, `/health`, `/metrics`, `/monitor`, `/slots`) | `src/serve/decide*`, `score*`, `metrics*`, `http_server.cpp` | TESTED | All routes + `/v1/systemone` + Prometheus/JSON metrics + `--causal-scoring` 501 generation gate verified on RTX 5060 Ti (`http_api_gpu`) |
| CLI-01 | `infernix` CLI, TOML config (`[serve]`/`[cli]`), precedence, logging, live stats | `apps/cli/`, `src/product/` | TESTED | `infernix-product` (`config_and_options`), `apps/infernix`, and `apps/infernix-serve` (`--plan` + HTTP server) compiled cleanly and smoke-tested on RTX 5060 Ti (`Qwen3_5ForCausalLM` v3 fixture) |
| CLI-02 | `infernix-perplexity` & `infernix-certify` executables | `apps/perplexity/`, `apps/certify/` | TESTED | `apps/infernix-perplexity` sliding-window NLL/perplexity and `apps/infernix-certify` IQS-2 (`reference`/`prefill`/`decode`/`verify`) + `llama.cpp` `_logits_` KLD interop (`llama_kld.rs`: `llama-base`, `llama-compare`, `llama-rows`, `--round-logits bf16`, `--softcap`, `--stride`, `--threads`) verified on RTX 5060 Ti & FP64 oracles (`llama_kld_test` 5/5); external `llama-perplexity`/C++ cross-binary run pending |
| LCH-01 | `infernix-launcher` supervisor, HTTP proxy, model switcher, HF downloader, library scanner, watchdog, API keys, routing, usage/chat/ablation/update | `src/launcher/`, `apps/launcher/main.cpp` | TESTED | `infernix-launcher-core` + `apps/infernix-launcher` (`downloads.rs`/`download_worker.rs` split, `#[cfg(windows)]` telemetry/PID/process/drive/`ps1` scripts passing `cargo check --target x86_64-pc-windows-gnu`; `unit_logic` 4/4, `live_download_and_hub` 2/2, `launcher_e2e` 1/1 on RTX 5060 Ti); physical Windows host runtime untested locally |
| LCH-02 | Embedded React 19 / TypeScript / Vite / Tailwind WebUI | `apps/launcher/web/` | TESTED | 10-page React 19 + TS + `vite-plugin-singlefile` SPA compiled (`tsc --noEmit && vite build`) into `apps/infernix-launcher/assets/index.html` and verified served on `/` (`launcher_e2e`) |
| TLS-01 | Conversion, artifact inspection, ablation, benchmark, quality/IQS-2, CUDA stack/PDL verification tools | `tools/`, `bench/`, `eval/` | TESTED | `apps/infernix-tools` pure-Rust HF->v3 converter (`hf_config.rs`/`hf_tensors.rs`/`hf_resources.rs`, `bf16|fp32|fp8|q8|q4|nvfp4`), `tools_e2e` 3/3, `hf_convert_e2e` 1/1, real 0.8B HF conversion E2E, `packaging/linux/install.sh`, & `package_release.ps1` |
