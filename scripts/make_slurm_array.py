#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from aerofoam_upt.config import load_config, project_paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate one OpenFOAM CFD case per SLURM array task")
    parser.add_argument("--config", default="config/workflow.example.yaml")
    parser.add_argument("--split", choices=["train", "validation", "test"])
    parser.add_argument("--openfoam-bashrc", default="/opt/openfoam14/etc/bashrc")
    parser.add_argument("--time", default="04:00:00")
    parser.add_argument("--memory", default="8G")
    parser.add_argument("--partition", default="compute")
    parser.add_argument("--max-concurrent", type=int, default=32)
    args = parser.parse_args()

    cfg = load_config(args.config)
    paths = project_paths(cfg)
    frame = pd.read_csv(paths["manifests"] / "cases.csv")
    frame = frame[frame["status"].isin(["case_created", "failed"])]
    if args.split:
        frame = frame[frame["split"] == args.split]
    if frame.empty:
        raise ValueError("No generated cases match the filters")

    output = Path("slurm")
    output.mkdir(exist_ok=True)
    case_list = output / "case_list.txt"
    case_list.write_text("\n".join(frame["case_dir"].astype(str)) + "\n", encoding="utf-8")

    nproc = int(cfg["solver"]["parallel"]["processes_per_case"])
    script = f'''#!/bin/bash
#SBATCH --job-name=airfoil-cfd
#SBATCH --partition={args.partition}
#SBATCH --array=0-{len(frame)-1}%{args.max_concurrent}
#SBATCH --nodes=1
#SBATCH --ntasks={nproc}
#SBATCH --cpus-per-task=1
#SBATCH --mem={args.memory}
#SBATCH --time={args.time}
#SBATCH --output=slurm/logs/%A_%a.out
#SBATCH --error=slurm/logs/%A_%a.err

set -euo pipefail
mkdir -p slurm/logs
source "{args.openfoam_bashrc}"
CASE_DIR=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "{case_list.resolve()}")
cd "$CASE_DIR"
./Allrun
'''
    script_path = output / "cfd_array.sbatch"
    script_path.write_text(script, encoding="utf-8")
    script_path.chmod(0o755)
    print(script_path)


if __name__ == "__main__":
    main()
