# Infernix Dependency Register

This register maps every external C++, CUDA, system, Python, and frontend dependency in `Wallawalla47/Infernix` (`cmake/Dependencies.cmake`, `third_party/`, `packaging/`, `eval/`, `apps/launcher/web/package.json`) to its native Rust or system equivalent, plus toolchain findings on the local host.

---

## 1. System & Hardware Dependencies

| Original Component | Upstream Requirement | Local Host Status | Rust Architecture Mapping |
|---|---|---|---|
| NVIDIA GPU | `sm_120a` (RTX 5090, 32 GB) | RTX 5060 Ti (`cc=12.0`, 16 GiB VRAM) | `libcuda.so.1` (CUDA Driver API 13.5 / `13050`) via dynamic/FFI bindings in `infernix-core` |
| CUDA Toolkit / Compiler | `nvcc >= 13.4` (`-arch=sm_120a`) | `nvcc 12.9.86` (fails on GCC 16 `libstdc++`), `clang++ 22.1.8` (`sm_120a` PTX OK), `libnvrtc 12.9.86` (`sm_120a` OK) | `infernix-ops/build.rs` supports `clang++ --cuda-gpu-arch=sm_120a`, `libnvrtc`, and `nvcc >= 13.4` |
| CUDA Runtime & NVTX | `CUDA::cudart`, `CUDA::nvtx3`, `CUDA::cuda_driver` | `libcudart.so.12.9.79`, `libcuda.so.1` present | Driver API (`cuInit`, `cuCtx*`, `cuMem*`, `cuStream*`, `cuGraph*`, `cuModule*`, `cuLaunchKernelEx`) + optional NVTX markers |
| FFmpeg | `libavformat >= 60`, `libavcodec >= 60`, `libavutil >= 58`, `libswscale >= 7` | System FFmpeg (`pkg-config`) | `ffmpeg-next` or narrow `bindgen`/FFI bindings in `infernix-media` |
| libjpeg-turbo | `find_package(JPEG)` (Pillow-exact decode) | System `libjpeg` (`pkg-config`) | Narrow FFI bindings to `libjpeg` (`jpeg_decompress_struct`) in `infernix-media` for exact Pillow parity |
| PDFium (optional) | `bblanchon/pdfium-binaries` via `PDFIUM_ROOT` | Optional runtime `.so` / `.dll` | Dynamic `libloading` FFI wrapper in `infernix-media` (explicitly refuses PDFs when absent) |
| libcurl | `libcurl >= 7.85` (media acquisition, HF downloads, updates) | Replaced by pure Rust HTTP | `reqwest` (with `rustls` TLS + proxy + redirect/protocol allowlisting) in `infernix-media` & `infernix-launcher-core` |
| Windows DXGI / winmm / WSL2 DXCore | `dxgi`, `winmm`, `dxcore` | Linux host (`#ifdef` gated) | `cfg(target_os = "windows")` via `windows` crate; Linux uses `libcuda` + `/proc/meminfo` + `sysfs/hwmon` |

---

## 2. Original `third_party/` C++ Libraries -> Native Rust Replacements

| Original `third_party/` | Purpose in Infernix | Native Rust Replacement |
|---|---|---|
| `nlohmann/json` | JSON parsing/serialization, ordered JSON objects | `serde`, `serde_json` (with `preserve_order` feature for exact property order!) |
| `tomlplusplus` | `--config FILE` TOML parsing | `toml` crate (`serde`) |
| `cpp-httplib` | HTTP/1.1 server, chunked SSE, multipart/range, loopback client | `hyper` + `tokio` + `http-body-util` + `tokio-util` (bounded worker pool, cancellation on drop, SSE streaming, chunked transfer) |
| `spdlog` | Structured colored console + rotating file logging | `tracing` + `tracing-subscriber` + custom `infernix-product` formatter matching exact log colors/levels/prefixes |
| `utf8proc` | Unicode NFC normalization & category classes for BPE tokenizers | `unicode-normalization` (`nfc`) + `unicode-general-category` / `ucd` in `infernix-text` |
| `llama-jinja` | Model chat template parsing & rendering + span tracking | Native Rust Jinja2 parser/evaluator in `infernix-text` with exact literal spans & source-coordinate regions |
| `xgrammar` | GBNF, Regex, JSON Schema -> per-token bitmask DFA/FSM & compiled cache | Native Rust grammar compiler + Earley/pushdown/DFA bitmask engine in `infernix-text` |

---

## 3. Core Rust Ecosystem Crates (Workspace `Cargo.toml`)

- **Async / HTTP / TLS**: `tokio`, `hyper`, `hyper-util`, `http`, `http-body-util`, `reqwest` (`rustls-tls`, `stream`), `tokio-stream`, `tower`.
- **Serialization & Hashing**: `serde`, `serde_json` (`preserve_order`), `toml`, `memmap2`, `xxhash-rust` (`xxh3`), `sha2`, `hex`, `base64`.
- **FP16 / BF16 / Numerics**: `half` (`f16`, `bf16`), `rand` / custom Philox/Gumbel-max matching Infernix RNG keys, `num-traits`.
- **CLI & System**: `libc` (POSIX `O_DIRECT`, `pread`, `mlock`, `PR_SET_PDEATHSIG`, `sched_setaffinity`), `libloading` (dynamic `libcuda.so.1`, `libnvrtc.so`, `libpdfium.so`), `png` (exact PNG decode/encode), `regex-syntax`.
- **Concurrency & Data Structures**: `parking_lot`, `crossbeam-channel`, `dashmap`, `smallvec`, `bytes`, `thiserror`, `anyhow` (apps only; typed `thiserror` enums inside library crates).
- **WebUI Embedding**: `rust-embed` or `include_bytes!` of the built single-file UI asset (`web/dist/`).

---

## 4. WebUI & Auxiliary Python Tooling

| Component | Original Stack | Target Status |
|---|---|---|
| Launcher WebUI (`apps/launcher/web`) | React 19.1, Vite 6.3, Tailwind 4.1, TanStack Query/Virtual, Recharts, Radix UI, Lucide, KaTeX, highlight.js | Ported to `web/` (`npm` present locally), built cleanly and embedded into `infernix-launcher` |
| `tools/convert`, `tools/artifact`, `tools/bench`, `tools/quality` | Python 3.11 (`safetensors`, `torch`/`numpy` for HF weights, `jinja2` oracle, `pytest`) | Reimplemented as native Rust CLI subcommands in `apps/infernix-tools` (artifact inspect/rename/upgrade, convert/quantize, benchmark suite); Python scripts retained only as isolated cross-verification reference or where PyTorch/HF reference is used for comparative testing |
| `tools/ablate` | Python refusal-direction fitter spawned by launcher | Native Rust fitter in `apps/infernix-tools` or isolated Python runner behind explicit launcher interface until Rust linear-algebra/PCA parity is verified |
