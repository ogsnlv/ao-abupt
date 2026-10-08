#!/usr/bin/env python3
import argparse

from aerofoam_upt.campaign import run_campaign


def main():
    parser = argparse.ArgumentParser(description="Run a validated, resumable CFD campaign and optional model training")
    parser.add_argument("--config", default="config/workflow.uav.yaml")
    parser.add_argument("--training-config", default="config/training.uav.yaml")
    parser.add_argument("--dataset-only", action="store_true")
    parser.add_argument("--deadline-epoch", type=float)
    args = parser.parse_args()
    status = run_campaign(args.config, None if args.dataset_only else args.training_config,
                          deadline_epoch=args.deadline_epoch)
    return 0 if status["stage"] in {"complete", "dataset_ready"} else 2


if __name__ == "__main__":
    raise SystemExit(main())
