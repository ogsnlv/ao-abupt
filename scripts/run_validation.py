#!/usr/bin/env python3
"""Run the predeclared validation study; no campaign is launched on a failed gate."""
from __future__ import annotations

import argparse
import json

from aerofoam_upt.validation import run_validation


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/workflow.uav.yaml")
    parser.add_argument("--root", default="work/uav_validation_c1m")
    parser.add_argument("--jobs", type=int, choices=(1, 2, 3), default=2)
    parser.add_argument("--prepare-only", action="store_true", help="Save the fixed plan and render dictionaries without CFD")
    args = parser.parse_args()
    report = run_validation(args.config, args.root, args.jobs, args.prepare_only)
    print(json.dumps({"status": report["status"], "pilot_accepted": report["pilot_accepted"],
                      "gate": str(args.root) + "/validation_gate.json"}, indent=2))
    return 0 if args.prepare_only or report["pilot_accepted"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
