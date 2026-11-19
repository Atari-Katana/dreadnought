# Dreadnought 1.0 — Antigravity Workspace Standing Rules

## Source of Truth
- Canonical architecture & 10-phase DAG: `docs/DREADNOUGHT_SPEC.md`
- Verbatim reference implementations & unit tests: `CHAT_BLUEPRINT.md`
- Linux release packager: `scripts/package_linux_release.sh`

## Non-Negotiable Engineering Laws
1. **Extract First, Never Re-Invent:** Before creating any file in Phases 1–10, inspect `CHAT_BLUEPRINT.md` for verbatim implementations, kernels, and unit tests.
2. **Zero Stubs or Placeholders:** `todo!()`, `unimplemented!()`, `// ...`, or skipped unit tests are strictly forbidden.
3. **Topological Verification Gate:** Build strictly one crate per step in the 10-phase DAG order (`core` -> `radix` -> `autotune` -> `rsi` -> `sched` -> `speculate` -> `warden` -> `kernels` -> `ipc-client` -> `server`), passing `cargo test -p <crate>` before advancing.
4. **Feature Hygiene:** Default `cargo test --workspace` MUST pass 100% on host memory without requiring an active CUDA context; CUDA/NVRTC/CubeCL paths sit cleanly behind `#[cfg(feature = "cuda")]`.
