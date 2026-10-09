#!/usr/bin/env python3
"""Train conditioned AB-UPT on the validated CFD dataset."""
from __future__ import annotations

import argparse
import json

from ab_upt.training import load_config, run_training, validate_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/training.uav.yaml")
    parser.add_argument("--resume", help="Trusted local last.pt from the same training implementation; "
                        "best.pt must be beside it")
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--validate-only", action="store_true",
                        help="Check data/splits/convention and training-only normalization without fitting")
    parser.add_argument("--epochs-this-run", type=int,
                        help="Pause after this many epochs, preserving a resumable checkpoint")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.device:
        config.setdefault("training", {})["device"] = args.device
    if args.epochs_this_run is not None and args.epochs_this_run < 1:
        parser.error("--epochs-this-run must be positive")
    if args.validate_only:
        _, result = validate_dataset(config["dataset_dir"])
    else:
        result = run_training(config, resume=args.resume, epochs_this_run=args.epochs_this_run)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
