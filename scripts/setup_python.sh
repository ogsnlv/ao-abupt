#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ! -x .venv/bin/python ]]; then
    # These PyTorch and PyG wheels are pinned for the Python 3.12 environment.
    python_bin="${PYTHON_BIN:-python3.12}"
    if command -v "$python_bin" >/dev/null 2>&1; then
        "$python_bin" -m venv .venv
    elif command -v uv >/dev/null 2>&1; then
        uv venv --seed --python 3.12 .venv
    else
        echo "Install Python 3.12 or set PYTHON_BIN to its executable." >&2
        exit 2
    fi
fi
.venv/bin/python - <<'PY'
import sys
if sys.version_info[:2] != (3, 12):
    raise SystemExit("The CUDA lock needs Python 3.12. Select a Python 3.12 .venv before continuing.")
PY
if ! .venv/bin/python -m pip --version >/dev/null 2>&1; then
    .venv/bin/python -m ensurepip --upgrade
fi
.venv/bin/python -m pip install -r requirements.lock.txt \
    --extra-index-url https://download.pytorch.org/whl/cu124 \
    --find-links https://data.pyg.org/whl/torch-2.6.0+cu124.html
.venv/bin/python -m pip check
