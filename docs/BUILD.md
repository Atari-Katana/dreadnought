# Build Guide

## Prerequisites

- **Rust toolchain**: Rust 2024 edition (`rustc 1.94.1` pinned in `rust-toolchain.toml`).
- **NVIDIA CUDA Driver & NVRTC**:
  - Runtime dynamic loading via `libloading` searches `libcuda.so.1` / `libcuda.so` and `libnvrtc.so` (verified on CUDA 12.9 driver 620.73.04 with `NVIDIA GeForce RTX 5060 Ti`).
  - No `nvcc` compile-time CUDA build step is needed for Cargo builds: all `.cu` kernels in `crates/infernix-ops/kernels/` are embedded at compile time and JIT-compiled via NVRTC for the active GPU's compute capability (`sm_XX` / `sm_120a`).
- **Node.js & npm** (only when rebuilding the embedded `infernix-launcher` React WebUI): Node >= 18 + `npm`. The compiled single-file bundle is checked into `apps/infernix-launcher/assets/index.html`.

## Build Commands

### WebUI Bundle (if editing `apps/infernix-launcher/web/src/`)

```bash
cd apps/infernix-launcher/web
npm install
npm run build
cp dist/index.html ../assets/index.html
```

### Debug & Release Workspace Builds

```bash
cargo build --workspace --bins
cargo build --release --workspace --bins
```

Produced binaries under `target/release/`:
- `infernix`
- `infernix-serve`
- `infernix-launcher`
- `infernix-perplexity`
- `infernix-certify`
- `infernix-tools`

### Full Static & Test Gate

```bash
python3 scripts/audit_repo.py --full
```
