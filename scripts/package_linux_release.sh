#!/usr/bin/env bash
# ==============================================================================
# Dreadnought 1.0 — Standalone Linux Release Packager
# Target Destination: ~/final/linux/dreadnought (Zero dev-tree dependencies)
# ==============================================================================
set -euo pipefail

WORKSPACE_DIR="${WORKSPACE_DIR:-$(pwd)}"
DEST_ROOT="${DEST_ROOT:-$HOME/final/linux/dreadnought}"
CARGO_FEATURES=()
CREATE_TARBALL=0
INSTALL_SYSTEMD=0

for arg in "$@"; do
  case "$arg" in
    --cuda) CARGO_FEATURES=("--features" "cuda") ;;
    --tarball) CREATE_TARBALL=1 ;;
    --enable-service) INSTALL_SYSTEMD=1 ;;
    --help|-h)
      echo "Usage: $0 [--cuda] [--tarball] [--enable-service]"
      echo "  --cuda            Compile with CUDA + NVRTC hardware acceleration"
      echo "  --tarball         Also emit ~/final/linux/dreadnought-1.0-linux-x86_64.tar.gz"
      echo "  --enable-service  Install and reload Fedora systemd --user unit immediately"
      exit 0
      ;;
    *)
      echo "Unknown option: $arg" >&2
      exit 1
      ;;
  esac
done

if [[ ! -f "$WORKSPACE_DIR/Cargo.toml" ]]; then
  echo "[ERROR] Cargo.toml not found in WORKSPACE_DIR=$WORKSPACE_DIR" >&2
  exit 1
fi

echo "╔══════════════════════════════════════════════════════════════════════╗"
echo "║          DREADNOUGHT 1.0 // LINUX PRODUCTION RELEASE PACKAGER        ║"
echo "╚══════════════════════════════════════════════════════════════════════╝"
echo "  Source Workspace : $WORKSPACE_DIR"
echo "  Release Target   : $DEST_ROOT"
echo "  Cargo Features   : ${CARGO_FEATURES[*]:-(host-default)}"
echo ""

echo "[1/6] Compiling LTO release binary..."
(
  cd "$WORKSPACE_DIR"
  RUSTFLAGS="${RUSTFLAGS:--C target-cpu=native}" \
    cargo build --release -p dreadnought-server "${CARGO_FEATURES[@]}"
)

RAW_BIN="$WORKSPACE_DIR/target/release/dreadnought"
if [[ ! -x "$RAW_BIN" ]]; then
  echo "[ERROR] Expected compiled binary at $RAW_BIN" >&2
  exit 1
fi

echo "[2/6] Staging standalone directory hierarchy at $DEST_ROOT..."
mkdir -p \
  "$DEST_ROOT/bin" \
  "$DEST_ROOT/etc" \
  "$DEST_ROOT/models" \
  "$DEST_ROOT/share/systemd" \
  "$DEST_ROOT/var/state"

install -m 0755 "$RAW_BIN" "$DEST_ROOT/bin/dreadnought"

echo "[3/6] Stripping symbol tables and verifying dynamic ELF linkage..."
if command -v objcopy >/dev/null 2>&1 && command -v strip >/dev/null 2>&1; then
  strip --strip-all "$DEST_ROOT/bin/dreadnought"
fi
BIN_SIZE_HUMAN="$(du -h "$DEST_ROOT/bin/dreadnought" | cut -f1)"
echo "  Stripped binary size: $BIN_SIZE_HUMAN"

if ldd "$DEST_ROOT/bin/dreadnought" | grep -F "$WORKSPACE_DIR" >/dev/null 2>&1; then
  echo "[ERROR] Binary contains RPATH/RUNPATH pointing into $WORKSPACE_DIR!" >&2
  exit 1
fi

ENV_FILE="$DEST_ROOT/etc/dreadnought.env"
if [[ ! -f "$ENV_FILE" ]]; then
  echo "[4/6] Writing default configuration to $ENV_FILE..."
  cat > "$ENV_FILE" <<EOF
# ==============================================================================
# Dreadnought 1.0 Production Runtime Configuration
# Loaded automatically by systemd --user unit and bin/dreadnought-ctl
# ==============================================================================
DREADNOUGHT_BIND=127.0.0.1:8080
DREADNOUGHT_UNIX_SOCKET=/run/user/$(id -u)/dreadnought/dreadnought.sock
DREADNOUGHT_DATA_DIR=$DEST_ROOT/var/state
# DREADNOUGHT_TARGET_MODEL=$DEST_ROOT/models/qwen2.5-14b-instruct-q4_k_m.gguf
# DREADNOUGHT_DRAFT_MODEL=$DEST_ROOT/models/qwen2.5-0.5b-instruct-q8_0.gguf
DREADNOUGHT_QDRANT_ADDR=127.0.0.1:6333
DREADNOUGHT_ENGRAM_COLLECTION=archive_engrams
RUST_LOG=info,dreadnought=info
LD_LIBRARY_PATH=/usr/local/cuda/lib64:/usr/lib64
EOF
  chmod 0600 "$ENV_FILE"
else
  echo "[4/6] Existing $ENV_FILE detected — preserving user settings."
fi

echo "[5/6] Generating Fedora systemd --user unit and control wrappers..."
cat > "$DEST_ROOT/share/systemd/dreadnought.service" <<'EOF'
[Unit]
Description=Dreadnought 1.0 Pure-Rust LLM Inference & RSI Daemon
Documentation=https://github.com/Atari-Katana
After=network-online.target

[Service]
Type=simple
WorkingDirectory=%h/final/linux/dreadnought
Environment="DREADNOUGHT_UNIX_SOCKET=%t/dreadnought/dreadnought.sock"
Environment="DREADNOUGHT_DATA_DIR=%h/final/linux/dreadnought/var/state"
EnvironmentFile=-%h/final/linux/dreadnought/etc/dreadnought.env
RuntimeDirectory=dreadnought
RuntimeDirectoryMode=0700
ExecStart=%h/final/linux/dreadnought/bin/dreadnought
Restart=on-failure
RestartSec=3s
TimeoutStopSec=20s
LimitMEMLOCK=infinity
LimitNOFILE=65536
NoNewPrivileges=yes
PrivateTmp=yes

[Install]
WantedBy=default.target
EOF

cat > "$DEST_ROOT/bin/dreadnought-ctl" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_FILE="$ROOT_DIR/etc/dreadnought.env"
if [[ -f "$ENV_FILE" ]]; then
  set -a
  # shellcheck disable=SC1090
  source "$ENV_FILE"
  set +a
fi
cmd="${1:-status}"
shift || true
case "$cmd" in
  top)
    exec "$ROOT_DIR/bin/dreadnought" top "${DREADNOUGHT_BIND:-127.0.0.1:8080}" "$@"
    ;;
  run-foreground)
    mkdir -p "$(dirname "${DREADNOUGHT_UNIX_SOCKET:-/tmp/dreadnought.sock}")"
    exec "$ROOT_DIR/bin/dreadnought" "$@"
    ;;
  start|stop|restart|status)
    exec systemctl --user "$cmd" dreadnought.service
    ;;
  logs)
    exec journalctl --user -u dreadnought.service -f -n 100
    ;;
  *)
    echo "Usage: dreadnought-ctl {start|stop|restart|status|logs|top|run-foreground}" >&2
    exit 1
    ;;
esac
EOF
chmod 0755 "$DEST_ROOT/bin/dreadnought-ctl"

cat > "$DEST_ROOT/install-service.sh" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
BUNDLE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
USER_SYSTEMD_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
mkdir -p "$USER_SYSTEMD_DIR"
install -m 0644 "$BUNDLE_DIR/share/systemd/dreadnought.service" "$USER_SYSTEMD_DIR/dreadnought.service"
systemctl --user daemon-reload
systemctl --user enable dreadnought.service
echo "[OK] Installed and enabled dreadnought.service in $USER_SYSTEMD_DIR"
echo "  Start now : systemctl --user start dreadnought.service"
echo "  Live TUI  : $BUNDLE_DIR/bin/dreadnought-ctl top"
echo "  Boot linger (optional headless autostart): loginctl enable-linger $USER"
EOF
chmod 0755 "$DEST_ROOT/install-service.sh"

cat > "$DEST_ROOT/uninstall-service.sh" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
USER_SYSTEMD_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
systemctl --user disable --now dreadnought.service 2>/dev/null || true
rm -f "$USER_SYSTEMD_DIR/dreadnought.service"
systemctl --user daemon-reload
echo "[OK] Removed dreadnought.service from systemd --user."
EOF
chmod 0755 "$DEST_ROOT/uninstall-service.sh"

echo "[6/6] Generating SHA256SUMS manifest..."
(
  cd "$DEST_ROOT"
  sha256sum \
    bin/dreadnought \
    bin/dreadnought-ctl \
    share/systemd/dreadnought.service \
    install-service.sh \
    uninstall-service.sh > SHA256SUMS
)

if [[ "$INSTALL_SYSTEMD" -eq 1 ]]; then
  "$DEST_ROOT/install-service.sh"
fi

if [[ "$CREATE_TARBALL" -eq 1 ]]; then
  TAR_OUT="$(dirname "$DEST_ROOT")/dreadnought-1.0-linux-x86_64.tar.gz"
  tar -C "$(dirname "$DEST_ROOT")" -czf "$TAR_OUT" "$(basename "$DEST_ROOT")"
  echo "  Created redistributable archive: $TAR_OUT"
fi

echo ""
echo "✔ Dreadnought 1.0 packaged cleanly at: $DEST_ROOT"
echo "  • Install Fedora user service : $DEST_ROOT/install-service.sh"
echo "  • Launch live ANSI cockpit    : $DEST_ROOT/bin/dreadnought-ctl top"
