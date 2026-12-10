# Infernix Native Rust Architecture

> **[ARCHIVAL PRE-IMPLEMENTATION DESIGN NOTE]**: This document was written during Phase Zero forensics before implementation. For the implemented 16-member Cargo workspace layout and NVRTC runtime `.cu` compilation pipeline (no `build.rs` C++ build step), see [ARCHITECTURE.md](ARCHITECTURE.md) and [BUILD.md](BUILD.md).

This document defines the initial Rust workspace design grounded in Infernix's subsystem ownership boundaries (`docs/maintainer/engine-architecture.md`).

---

## 1. Architectural Principles & File Rules

1. **Strict `<= 500` lines per file** (target 250–400 lines) across `.rs`, `.cu`, `.cuh`, `.py`, `.ts`, `.tsx`, `build.rs`, and tests.
2. **One file, one functional responsibility**: no `utils.rs`, `helpers.rs`, `common.rs`, `misc.rs`.
3. **Acyclic crate DAG**: lower crates never depend on higher crates; CUDA resource lifetimes are enforced via RAII types (`DeviceContext`, `CudaStream`, `CudaEvent`, `DeviceBuffer`, `VmmRegion`, `PinnedBuffer`, `CudaGraphExec`).
4. **Static dispatch over dynamic plugins**: explicit enum/struct dispatch for the three model families (`qwen3_5`, `qwen4`, `inkling2`), 28 `QType` formats, and 8 `KvCacheStorage` profiles.
5. **No C++ engine FFI**: Rust owns all application logic, execution scheduling, tensor/weight views, memory planning, artifact loading, tokenization, templates, grammars, HTTP serving, CLI, and launcher supervision. CUDA device kernels (`.cu`/`.cuh`) are compiled to PTX/cubin and launched by Rust via the CUDA Driver API (`libcuda.so.1` / `nvcuda.dll`) or NVRTC (`libnvrtc`).

---

## 2. Workspace Layout & Crate Dependency DAG

```text
dreadnought/
├── Cargo.toml                  (workspace manifest)
├── Cargo.lock
├── rust-toolchain.toml         (pinned Rust 1.94+)
├── crates/
│   ├── infernix-core/          (CUDA driver/NVRTC FFI, VMM, graphs, PDL, pinned RAM, O_DIRECT, Tensor/DType/Weight, KV/state stores, xxh3)
│   ├── infernix-artifact/      (v3 .infernix/.ninfer framing, sharding, JSON schema, layouts, materializer, safetensors, PEFT LoRA, ablate sidecar)
│   ├── infernix-text/          (BPE tokenizers, Jinja2 template engine + source spans, GBNF/Regex/JSON-Schema/Choice grammar compiler & mask cache)
│   ├── infernix-media/         (JPEG/PNG/FFmpeg video/PDFium decode, Pillow resize, HTTP/data-URI/local acquire, single-flight media cache)
│   ├── infernix-ops/           (build-time clang/NVRTC sm_120a PTX/cubin kernel compilation + typed Rust Op wrappers & workspace sizing)
│   ├── infernix-models/        (qwen3_5, qwen4, inkling2, ablate: config, binder, parameters, frontend, program, forward, speculative)
│   ├── infernix-runtime/       (Engine, EngineHost, Scheduler, HybridResourceManager, PrefixIndex, ExpertOffload, CausalScoreCore)
│   ├── infernix-product/       (TOML config, CLI/serve flag resolution, structured colored logging, prompt input, shared option structs)
│   ├── infernix-serving/       (HTTP server, OpenAI Chat & Responses, Anthropic Messages, /v1/decide, /v1/score, SSE, metrics, console stats)
│   └── infernix-launcher-core/ (child server supervisor, HTTP proxy, model switcher, HF downloader, library scanner, API keys, watchdog, ablation runner)
├── apps/
│   ├── infernix/               (CLI binary)
│   ├── infernix-serve/         (HTTP server binary)
│   ├── infernix-launcher/      (Supervisor + embedded WebUI binary)
│   ├── infernix-perplexity/    (CausalScoring evaluator binary)
│   ├── infernix-certify/       (IQS-2 certification arm runner binary)
│   └── infernix-tools/         (Artifact inspect/rename/upgrade, model converter/validator, bench, PDL/SASS audit binaries)
├── web/                        (React 19 + TypeScript + Vite WebUI built & embedded into infernix-launcher)
├── tests/                      (workspace integration, numerical oracle, artifact, serving, concurrency, GPU tests)
├── scripts/                    (automated <=500-line checker, placeholder detector, fmt/clippy/audit runners)
└── docs/                       (architecture, specs, parity matrix, validation, performance, limitations)
```

### Dependency Direction (Strictly Acyclic)
- **Tier 0**: `infernix-core`
- **Tier 1**: `infernix-artifact`, `infernix-text`, `infernix-media`, `infernix-ops` (depend on `infernix-core`)
- **Tier 2**: `infernix-models` (depends on `infernix-core`, `infernix-artifact`, `infernix-text`, `infernix-media`, `infernix-ops`)
- **Tier 3**: `infernix-runtime` (depends on `infernix-core`, `infernix-artifact`, `infernix-text`, `infernix-ops`, `infernix-models`)
- **Tier 4**: `infernix-product` (depends on `infernix-core`, `infernix-runtime`, `infernix-media`)
- **Tier 5**: `infernix-serving`, `infernix-launcher-core` (depend on `infernix-core`, `infernix-artifact`, `infernix-text`, `infernix-media`, `infernix-runtime`, `infernix-product`)
- **Tier 6**: `apps/*`

---

## 3. Crate Responsibilities & Module Boundaries

| Crate | Single-Responsibility Module Areas |
|---|---|
| `infernix-core` | `cuda/{driver,context,stream,event,memory,vmm,graph,nvrtc,pdl}`, `host/{pinned,topology,worker_pool,ram_monitor,io_priority}`, `io/{direct_file,read_queue,scratch_file}`, `telemetry/{vram_budget,gpu_stats,link_probe}`, `tensor/{dtype,layout,tensor,weight,weight_view,ggml}`, `storage/{arena,paged_kv,cyclic_kv,linear_state,replay_records,host_kv_arena}`, `hash/xxh3` |
| `infernix-artifact` | `framing`, `file_io`, `schema`, `formats`, `layouts`, `reader`, `binder`, `materializer`, `views`, `safetensors`, `peft_lora`, `ablate_sidecar` |
| `infernix-text` | `unicode`, `tokenizer/{qwen,qwen4,inkling,registry}`, `jinja/{lexer,parser,eval,spans}`, `grammar/{gbnf,regex,json_schema,dfa,mask_cache}`, `tools/{parser,repair}`, `stop_control`, `reasoning_guard` |
| `infernix-media` | `acquire/{local,http,data_uri}`, `decode/{jpeg,png,ffmpeg,resize}`, `pdf`, `cache` |
| `infernix-ops` | `build.rs` (kernel manifest & `clang++ sm_120a` / NVRTC PTX compiler), `ptx_registry`, `kernels/{...}` (`.cu`/`.cuh` split <= 500 lines), `wrappers/{linear,linear_fused,attention,qsa,kv_cache,gdn,conv,moe,speculative,sampling,lora,loop_op,ablate,lossless}` |
| `infernix-models` | `ablate/{binding,gate,parameters}`, `qwen3_5/{config,load,parameters,frontend,forward,draft,program}`, `qwen4/{config,load,ngram,parameters,frontend,forward,draft,program}`, `inkling2/{config,load,parameters,frontend,forward,dspark,dflash2,program}` |
| `infernix-runtime` | `contract/{program,request,resources,sampling,timing}`, `engine/{core,plan,host,model_shelf,causal_score,metrics,next_turn}`, `scheduler/{queue,permits,preemption,replay}`, `prefix_cache/{index,taps,cost,host_store,ssd_tier,persist}`, `expert_offload/{cache,host_tier,predictor,controller}`, `speculative/{adaptive,tree_width,ngram_archive}` |
| `infernix-product` | `config_file`, `args`, `logging`, `prompt_input`, `option_groups` |
| `infernix-serving` | `http_server`, `auth`, `cors`, `openai_chat`, `openai_responses`, `responses_store`, `anthropic_messages`, `decide`, `score`, `models_route`, `metrics_route`, `monitor_route`, `slots_route`, `sse`, `tool_loop_guard`, `citations`, `console_stats` |
| `infernix-launcher-core` | `supervisor`, `process`, `proxy`, `router`, `library_scan`, `downloads`, `hf_hub`, `config_store`, `api_keys`, `usage`, `chats`, `events`, `logs`, `telemetry`, `ablation`, `updates`, `embedded_ui` |

---

## 4. CUDA Interoperability Strategy (`sm_120a` on CUDA 12.9 / 13.5+)

Because `infernix-ops` contains SM120 Blackwell kernels (including warp-specialized `setmaxnreg` and tensor-core MMA/TMA instructions):
1. **Device compilation**: `infernix-ops/build.rs` compiles `.cu` kernel translation units directly to PTX / cubin for `sm_120a`:
   - Primary path when `nvcc >= 13.4` and compatible host compiler exist: `nvcc -arch=sm_120a` (with non-RDC compilation for warp-specialized `setmaxnreg` kernels).
   - Verified local path (CUDA 12.9 + GCC 16 host): `clang++ -x cuda --cuda-device-only --cuda-gpu-arch=sm_120a` (which emits `.version 8.8 .target sm_120a` PTX cleanly) assembled/loaded via CUDA Driver API (`cuModuleLoadDataEx` / `cuLibraryLoadData`, UMD 13.5 JIT) or `libnvrtc.so.12.9.86` (`--gpu-architecture=sm_120a`).
2. **Kernel loading & lazy RAM management**: Mirror Infernix's lazy per-module loading so host RAM stays bounded, and keep kernel image memory accounted for in `Engine::plan()`.
3. **PDL & Stack safety**: Automated build/test script inspects compiled SASS (`nvdisasm` / `cuobjdump`) to enforce zero unapproved pre-wait global loads and bounded per-thread stack/local memory.
