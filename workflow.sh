#!/usr/bin/env bash
set -o pipefail
cd "$(dirname "$0")"
CONFIG=${1:-config/workflow.example.yaml}
# OpenFOAM's bashrc consumes positional arguments as setup files.
set --
source scripts/environment.sh || exit $?
set -e

if [[ ${WM_PROJECT_VERSION:-} != v2512 ]]; then
    echo "Expected OpenFOAM v2512, found ${WM_PROJECT_VERSION:-unset}." >&2
    exit 2
fi

PYTHON_BIN=python
if [[ -x .venv/bin/python ]]; then
    PYTHON_BIN=.venv/bin/python
fi

"$PYTHON_BIN" scripts/00_preflight.py --config "$CONFIG"
"$PYTHON_BIN" scripts/01_prepare_airfoils.py --config "$CONFIG"
"$PYTHON_BIN" scripts/02_generate_manifest.py --config "$CONFIG"
"$PYTHON_BIN" scripts/03_build_meshes.py --config "$CONFIG" --execute
"$PYTHON_BIN" scripts/04_create_cases.py --config "$CONFIG"
"$PYTHON_BIN" scripts/05_run_cases.py --config "$CONFIG" --jobs 1
"$PYTHON_BIN" scripts/06_extract_cases.py --config "$CONFIG"
"$PYTHON_BIN" scripts/07_pack_dataset.py --config "$CONFIG"
