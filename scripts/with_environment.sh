#!/usr/bin/env bash
AIRFOIL_EXEC_ARGS=("$@")
set --
source "$(dirname "${BASH_SOURCE[0]}")/environment.sh" || exit $?
cd "$AIRFOIL_PROJECT_ROOT" || exit 1
exec "${AIRFOIL_EXEC_ARGS[@]}"
