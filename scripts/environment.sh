#!/usr/bin/env bash
# Source this from the repository, or use scripts/with_environment.sh COMMAND.
AIRFOIL_PROJECT_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
AIRFOIL_LOCAL_FOAM="$AIRFOIL_PROJECT_ROOT/.tools/openfoam2512-root/usr/lib/openfoam/openfoam2512/etc/bashrc"
if [[ -n ${OPENFOAM_BASHRC:-} ]]; then
    source "$OPENFOAM_BASHRC"
elif [[ -f "$AIRFOIL_LOCAL_FOAM" ]]; then
    source "$AIRFOIL_LOCAL_FOAM"
elif [[ -f /usr/lib/openfoam/openfoam2512/etc/bashrc ]]; then
    source /usr/lib/openfoam/openfoam2512/etc/bashrc
else
    echo "OpenCFD v2512 missing. Run python3 scripts/install_openfoam.py." >&2
    return 2
fi
if [[ ${WM_PROJECT_VERSION:-} != v2512 ]]; then
    echo "Expected OpenCFD v2512, got ${WM_PROJECT_VERSION:-unset}." >&2
    return 2
fi
export PATH="$AIRFOIL_PROJECT_ROOT/.venv/bin:$PATH"
export LD_LIBRARY_PATH="$AIRFOIL_PROJECT_ROOT/.tools/openfoam2512-root/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export OPENBLAS_NUM_THREADS=${AIRFOIL_BLAS_THREADS:-1}
export MKL_NUM_THREADS=${AIRFOIL_BLAS_THREADS:-1}
export MPLBACKEND=Agg
