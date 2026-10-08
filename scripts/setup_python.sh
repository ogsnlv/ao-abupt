#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python3 -m venv --without-pip .venv
if ! .venv/bin/python -m pip --version >/dev/null 2>&1; then
    .venv/bin/python - <<'PY'
import pathlib, subprocess, urllib.request
path = pathlib.Path('.tools/get-pip.py')
path.parent.mkdir(exist_ok=True)
urllib.request.urlretrieve('https://bootstrap.pypa.io/get-pip.py', path)
subprocess.run(['.venv/bin/python', str(path)], check=True)
PY
fi
.venv/bin/python -m pip install -r requirements.lock.txt \
    --extra-index-url https://download.pytorch.org/whl/cu124 \
    --find-links https://data.pyg.org/whl/torch-2.6.0+cu124.html
