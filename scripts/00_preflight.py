#!/usr/bin/env python3
"""Preflight checks for the airfoil OpenFOAM campaign."""
from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

from aerofoam_upt.config import load_config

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
    parser.add_argument("--config", default="config/workflow.example.yaml")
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

    solver = "simpleFoam" if cfg["solver"]["family"] == "incompressible_steady_rans" else "rhoSimpleFoam"
    missing = [name for name in (*REQUIRED_OPENFOAM_COMMANDS, solver) if shutil.which(name) is None]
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

    nproc = int(cfg["solver"]["parallel"]["processes_per_case"])
    if nproc < 1:
        print("processes_per_case must be at least one.", file=sys.stderr)
        return 4
    print(f"MPI ranks/case: {nproc}")
    print("Preflight checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
