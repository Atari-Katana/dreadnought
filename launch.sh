#!/usr/bin/env bash
set -euo pipefail

SCRIPT_PATH="${BASH_SOURCE[0]}"
if command -v readlink >/dev/null 2>&1; then
  RESOLVED="$(readlink -f "${SCRIPT_PATH}" 2>/dev/null || printf '%s' "${SCRIPT_PATH}")"
else
  RESOLVED="${SCRIPT_PATH}"
fi
ROOT="$(cd "$(dirname "${RESOLVED}")" && pwd)"
CUDA_HOME_LOCAL="${HOME:-}/.local/cuda-13.4"

if [[ -d "${CUDA_HOME_LOCAL}/bin" && ":${PATH}:" != *":${CUDA_HOME_LOCAL}/bin:"* ]]; then
  export PATH="${CUDA_HOME_LOCAL}/bin:${PATH}"
fi
if [[ -d "${CUDA_HOME_LOCAL}/lib64" && ":${LD_LIBRARY_PATH:-}:" != *":${CUDA_HOME_LOCAL}/lib64:"* ]]; then
  export LD_LIBRARY_PATH="${CUDA_HOME_LOCAL}/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
fi

if ! command -v python3 >/dev/null 2>&1; then
  echo "error: python3 is required to run ${ROOT}/scripts/launch_runner.py" >&2
  exit 1
fi

export PYTHONPATH="${ROOT}/scripts${PYTHONPATH:+:${PYTHONPATH}}"
exec python3 "${ROOT}/scripts/launch_runner.py" "$@"
