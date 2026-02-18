#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_PYTHON="${ROOT_DIR}/.venv/bin/python"
CONFIG_PATH="${1:-configs/full.yaml}"

if [[ ! -x "${VENV_PYTHON}" ]]; then
  echo "Missing virtualenv interpreter at ${VENV_PYTHON}. Run 'make setup' first." >&2
  exit 1
fi

cd "${ROOT_DIR}"
PYTHONPATH=src "${VENV_PYTHON}" scripts/data.py --config "${CONFIG_PATH}"
