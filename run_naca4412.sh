#!/usr/bin/env bash
# Run one NACA4412 steady-RANS case: Re, Mach, alpha [deg], Tu [fraction].
set -o pipefail

cd "$(dirname "$0")"
AIRFOIL_SINGLE_ARGS=("$@")
set --
source scripts/environment.sh || exit $?
set -- "${AIRFOIL_SINGLE_ARGS[@]}"
set -e
[[ ${WM_PROJECT_VERSION:-} == v2512 ]] || { echo "This workflow requires OpenFOAM v2512." >&2; exit 2; }

PYTHON=.venv/bin/python
[[ -x "$PYTHON" ]] || PYTHON=python
CONFIG=work/naca4412_single/config.yaml
mkdir -p "$(dirname "$CONFIG")"

# Tiny nonzero intervals satisfy the campaign sampler while representing one
# prescribed operating point to approximately 12 significant digits.
"$PYTHON" - "$CONFIG" "${1:-1.0e6}" "${2:-0.15}" "${3:-4.0}" "${4:-0.001}" "${MPI_RANKS:-4}" <<'PY'
import sys, yaml

path, re, ma, alpha, tu, ranks = sys.argv[1:]
with open("config/workflow.yaml", encoding="utf-8") as stream:
    cfg = yaml.safe_load(stream)
cfg["project"]["root"] = "work/naca4412_single"
cfg["airfoils"]["input_dir"] = "work/naca4412_single/no_raw_airfoils"
cfg["airfoils"]["naca_codes"] = ["4412"]
cfg["sampling"]["cases_per_airfoil"] = 1
for key, value in (("reynolds", re), ("mach", ma), ("alpha_deg", alpha),
                   ("turbulence_intensity", tu)):
    value = float(value)
    delta = max(abs(value), 1.0) * 1e-12
    cfg["sampling"][key] = [value, value + delta]
cfg["solver"]["parallel"]["processes_per_case"] = int(ranks)
with open(path, "w", encoding="utf-8") as stream:
    yaml.safe_dump(cfg, stream, sort_keys=False)
PY

"$PYTHON" scripts/00_preflight.py --config "$CONFIG"
"$PYTHON" scripts/01_prepare_airfoils.py --config "$CONFIG"
"$PYTHON" scripts/02_generate_manifest.py --config "$CONFIG"
"$PYTHON" scripts/03_build_meshes.py --config "$CONFIG" --execute
"$PYTHON" scripts/04_create_cases.py --config "$CONFIG" --limit 1
"$PYTHON" scripts/05_run_cases.py --config "$CONFIG" --limit 1 --jobs 1 --stream

echo "Finished. Inspect work/naca4412_single/cases/*/qc.json"
