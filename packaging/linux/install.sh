#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PREFIX="${PREFIX:-$HOME/.local}"
BINDIR="${PREFIX}/bin"

echo "[1/3] Building release WebUI & Infernix workspace binaries..."
if [[ -d "${ROOT}/apps/infernix-launcher/web" && -x "$(command -v npm || true)" ]]; then
  (cd "${ROOT}/apps/infernix-launcher/web" && npm ci --no-audit --no-fund || npm install)
  (cd "${ROOT}/apps/infernix-launcher/web" && npm run build)
  mkdir -p "${ROOT}/apps/infernix-launcher/assets"
  cp "${ROOT}/apps/infernix-launcher/web/dist/index.html" "${ROOT}/apps/infernix-launcher/assets/index.html"
fi

cargo build --manifest-path "${ROOT}/Cargo.toml" --release --workspace --bins

echo "[2/3] Installing binaries into ${BINDIR}..."
mkdir -p "${BINDIR}"
for bin in infernix infernix-serve infernix-launcher infernix-perplexity infernix-certify infernix-tools; do
  install -m 0755 "${ROOT}/target/release/${bin}" "${BINDIR}/${bin}"
done

echo "[3/3] Verifying installed executables..."
for bin in infernix infernix-serve infernix-launcher infernix-perplexity infernix-certify infernix-tools; do
  "${BINDIR}/${bin}" --help >/dev/null
done
echo "Installed 6 Infernix binaries into ${BINDIR}."
