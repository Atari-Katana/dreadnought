#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PREFIX="${PREFIX:-$HOME/.local}"
BINDIR="${PREFIX}/bin"

echo "[1/3] Building release WebUI & Infer workspace binaries..."
if [[ -d "${ROOT}/apps/infer-launcher/web" && -x "$(command -v npm || true)" ]]; then
  (cd "${ROOT}/apps/infer-launcher/web" && npm ci --no-audit --no-fund || npm install)
  (cd "${ROOT}/apps/infer-launcher/web" && npm run build)
  mkdir -p "${ROOT}/apps/infer-launcher/assets"
  cp "${ROOT}/apps/infer-launcher/web/dist/index.html" "${ROOT}/apps/infer-launcher/assets/index.html"
fi

cargo build --manifest-path "${ROOT}/Cargo.toml" --release --workspace --bins

echo "[2/3] Installing binaries into ${BINDIR}..."
mkdir -p "${BINDIR}"
for bin in infer infer-serve infer-launcher infer-perplexity infer-certify infer-tools; do
  install -m 0755 "${ROOT}/target/release/${bin}" "${BINDIR}/${bin}"
done

echo "[3/3] Verifying installed executables..."
for bin in infer infer-serve infer-launcher infer-perplexity infer-certify infer-tools; do
  "${BINDIR}/${bin}" --help >/dev/null
done
echo "Installed 6 Infer binaries into ${BINDIR}."
