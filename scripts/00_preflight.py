#!/usr/bin/env python3
"""Preflight checks for the airfoil OpenFOAM campaign."""
from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

from ao_abupt.config import load_config, solver_case_timeout
from ao_abupt.validation import validation_mesh_estimates

REQUIRED_OPENFOAM_COMMANDS = (
    "blockMesh",
    "transformPoints",
    "extrudeMesh",
    "checkMesh",
    "decomposePar",
    "reconstructPar",
    "foamToVTK",
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/workflow.uav.yaml")
    parser.add_argument(
        "--allow-no-openfoam",
        action="store_true",
        help="Return success when only the Python preprocessing stack is available.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    print(f"Configuration: {Path(args.config).resolve()}")
    print(f"Work root:     {cfg['project']['root']}")
    print(f"Airfoil input: {cfg['airfoils']['input_dir']}")
    timeout = solver_case_timeout(cfg["solver"])
    print("Production timeout per case:", "none" if timeout is None else f"{timeout:g} s")

    nproc = int(cfg["solver"]["parallel"]["processes_per_case"])
    if nproc < 1:
        print("processes_per_case must be at least one.", file=sys.stderr)
        return 4
    try:
        estimates = validation_mesh_estimates(cfg)
    except ValueError as error:
        print(error, file=sys.stderr)
        return 5
    for name, value in estimates.items():
        print(f"{name:24s} estimated wake aspect ratio {value:,.0f}")
    commands = [*REQUIRED_OPENFOAM_COMMANDS, "simpleFoam"]
    if nproc > 1:
        commands.append("mpirun")
    missing = [name for name in commands if shutil.which(name) is None]
    if missing:
        print("Missing OpenFOAM commands: " + ", ".join(missing), file=sys.stderr)
        return 0 if args.allow_no_openfoam else 2

    version_text = os.environ.get("WM_PROJECT_VERSION", "")
    print(f"OpenFOAM:      {version_text or '<unknown>'}")
    if version_text != "v2512":
        print(
            "This workflow targets OpenCFD OpenFOAM v2512. Source its etc/bashrc "
            "before running the workflow.",
            file=sys.stderr,
        )
        return 3

    print(f"MPI ranks/case: {nproc}")
    print("Preflight checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
