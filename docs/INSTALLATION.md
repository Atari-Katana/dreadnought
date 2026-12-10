# Installation Guide

## Linux Installation

Run the repository installer script to build the WebUI (when `npm` is available), compile release binaries, install all six executables to `${PREFIX:-$HOME/.local}/bin`, and verify `--help` on each executable:

```bash
./packaging/linux/install.sh
# Or custom prefix:
PREFIX=/usr/local ./packaging/linux/install.sh
```

Ensure `$HOME/.local/bin` (or `$PREFIX/bin`) is on `PATH`.

### Runtime Dynamic Library Requirements (Linux)

- `libcuda.so.1` (from the NVIDIA GPU driver)
- `libnvrtc.so` (from the CUDA toolkit or driver runtime; `/usr/local/cuda/lib64` should be on `ldconfig` / `LD_LIBRARY_PATH` if not in standard system library paths)
- `nvidia-smi` (optional, used by `infernix-launcher` telemetry for GPU temp/utilization alongside CUDA driver memory queries)

## Windows Packaging

> **Windows Cross-Compilation Status**: All 16 crates/apps now pass `cargo check --workspace --all-targets --target x86_64-pc-windows-gnu` via `direct_io_win.rs` and `#[cfg(windows)]` Win32 backends (execution on a native Windows GPU host has not yet been run; see [docs/KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md)).

Run the PowerShell release bundler from a Windows developer shell with Rust and Node.js installed:

```powershell
.\packaging\windows\package_release.ps1 -OutDir dist -Version 0.1.0
```

This builds release binaries (`*.exe`), copies `README.md` and `docs/`, and creates `dist/infernix-0.1.0-windows-x64.zip`.
