#!/usr/bin/env python3
"""Run the predeclared validation study; no campaign is launched on a failed gate."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ao_abupt.validation import configured_validation_root, run_validation


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/workflow.uav.yaml")
    parser.add_argument("--root", type=Path, help="Defaults to the directory of campaign.validation_gate")
    parser.add_argument("--jobs", type=int, choices=(1, 2, 3), default=2)
    parser.add_argument("--prepare-only", action="store_true", help="Save the fixed plan and render dictionaries without CFD")
    args = parser.parse_args()
    root = args.root or configured_validation_root(args.config)
    report = run_validation(args.config, root, args.jobs, args.prepare_only)
    print(json.dumps({"status": report["status"], "pilot_accepted": report["pilot_accepted"],
                      "gate": str(root / "validation_gate.json")}, indent=2))
    return 0 if args.prepare_only or report["pilot_accepted"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
