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

> **Current Windows Build Blocker**: Windows native compilation is currently blocked by POSIX `libc`/`O_DIRECT` calls in `crates/infernix-core/src/direct_io.rs` and several secondary Linux `/proc/*` runtime gaps (see [docs/KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md)). The packaging script below is ready once Windows I/O portability is implemented.

Run the PowerShell release bundler from a Windows developer shell with Rust and Node.js installed:

```powershell
.\packaging\windows\package_release.ps1 -OutDir dist -Version 0.1.0
```

This builds release binaries (`*.exe`), copies `README.md` and `docs/`, and creates `dist/infernix-0.1.0-windows-x64.zip`.
