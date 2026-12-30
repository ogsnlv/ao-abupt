#!/usr/bin/env python3
"""Run pilot validation, CFD generation, and training in one process under one deadline."""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import json
import math
import signal
import time
from datetime import datetime, timezone
from pathlib import Path

from ao_abupt.campaign import (
    SOURCE_IDENTITY_SCHEMA_VERSION,
    _cfd_source_hashes,
    _training_source_hashes,
    atomic_json,
    run_campaign,
)
from ao_abupt.config import config_sha256, load_config
from ao_abupt.validation import run_validation


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/workflow.uav.yaml")
    parser.add_argument("--training-config", default="config/training.uav.yaml")
    parser.add_argument("--root", type=Path, help="Defaults to a run directory beside the configured campaign")
    parser.add_argument("--validation-root", help="Defaults to the directory of campaign.validation_gate")
    parser.add_argument("--deadline-utc", help="Absolute deadline, e.g. 2026-10-15T13:53:46Z; "
                                               "it can only shorten the saved budget")
    args = parser.parse_args(argv)
    args.config = str(Path(args.config).resolve())
    args.training_config = str(Path(args.training_config).resolve())
    cfg = load_config(args.config)
    gate_path = Path(cfg["campaign"]["validation_gate"]).resolve()
    args.validation_root = str(Path(args.validation_root).resolve() if args.validation_root else gate_path.parent)
    campaign = Path(cfg["project"]["root"]).resolve()
    # Keep the shared clock and provenance with the selected campaign family.
    if args.root is not None:
        root = args.root.resolve()
    elif campaign.name == "uav_campaign" or campaign.name.startswith("uav_campaign_"):
        root = campaign.with_name("uav_run" + campaign.name.removeprefix("uav_campaign"))
    else:
        root = campaign.with_name(campaign.name + "_run")
    root.mkdir(parents=True, exist_ok=True)
    lock = root / ".pipeline.lock"
    # The kernel releases flock when its owner dies; the file itself is never removed.
    lock_stream = lock.open("a+")
    try:
        fcntl.flock(lock_stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock_stream.close()
        raise RuntimeError(f"Another pipeline owns {lock}") from None
    signalled = False
    status = {"stage": "initializing"}

    def update(stage, **extra):
        status.update(stage=stage, updated_utc=datetime.now(timezone.utc).isoformat(), **extra)
        atomic_json(root / "pipeline_status.json", status)
        print(json.dumps(status), flush=True)

    def request_stop(_signum, _frame):
        nonlocal signalled
        signalled = True

    handlers = {sig: signal.signal(sig, request_stop) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        provenance = {
            "configuration_sha256": config_sha256(args.config),
            "training_configuration_sha256": hashlib.sha256(Path(args.training_config).read_bytes()).hexdigest(),
            "cfd_source_sha256": _cfd_source_hashes(),
            "training_source_sha256": _training_source_hashes(),
            "validation_root": args.validation_root,
            "campaign_root": cfg["project"]["root"],
        }
        plan_path = root / "pipeline_plan.json"
        if plan_path.exists():
            plan = json.loads(plan_path.read_text())
            if plan.get("schema_version") != SOURCE_IDENTITY_SCHEMA_VERSION:
                raise RuntimeError("Unsupported pipeline plan schema; use a new run root and revalidate")
            if plan["provenance"] != provenance:
                raise RuntimeError("Pipeline inputs changed; use a new run root and revalidate")
        else:
            maximum_hours = float(cfg["campaign"]["maximum_wall_hours"])
            if not math.isfinite(maximum_hours) or maximum_hours <= 0:
                raise ValueError("maximum_wall_hours must be finite and positive")
            started = time.time()
            plan = {"schema_version": SOURCE_IDENTITY_SCHEMA_VERSION,
                    "started_epoch": started, "deadline_epoch": started + 3600 * maximum_hours,
                    "provenance": provenance}
        deadline = float(plan["deadline_epoch"])
        if args.deadline_utc:
            moment = datetime.fromisoformat(args.deadline_utc.replace("Z", "+00:00"))
            if moment.tzinfo is None:
                raise ValueError("--deadline-utc needs a time zone, e.g. 2026-10-15T13:53:46Z")
            deadline = min(deadline, moment.timestamp())
        if not math.isfinite(deadline):
            raise ValueError("Pipeline deadline must be finite")

        def stopped() -> bool:
            return signalled or time.time() >= deadline

        gate = Path(args.validation_root) / "validation_gate.json"
        if gate_path != gate:
            raise RuntimeError("Campaign validation_gate must match --validation-root/validation_gate.json")
        deadline_utc = datetime.fromtimestamp(deadline, timezone.utc).isoformat()
        plan["deadline_epoch"] = deadline
        atomic_json(plan_path, plan)
        if stopped():
            update("stopped", reason="requested_stop_or_wall_time_budget", deadline_utc=deadline_utc)
            return 2
        update("validation", deadline_utc=deadline_utc)
        with (root / "validation.log").open("a") as log, contextlib.redirect_stdout(log):
            report = run_validation(args.config, args.validation_root, int(cfg["campaign"]["jobs"]),
                                    stopped=stopped)
        if stopped():
            update("stopped", reason="requested_stop_or_wall_time_budget")
            return 2
        if report.get("pilot_accepted") is not True:
            raise RuntimeError("Validation did not pass; campaign withheld")
        update("campaign_and_training", deadline_utc=deadline_utc)
        with (root / "campaign_and_training.log").open("a") as log, contextlib.redirect_stdout(log):
            receipt = run_campaign(args.config, args.training_config, deadline_epoch=deadline, stopped=stopped)
        if receipt.get("stage") != "complete":
            if stopped():
                update("stopped", reason="requested_stop_or_wall_time_budget")
                return 2
            raise RuntimeError(f"Training remains incomplete: {receipt.get('stage')}")
        update("complete", training_output=receipt["training_output"])
        return 0
    except Exception as error:
        update("needs_attention", error=repr(error))
        raise
    finally:
        fcntl.flock(lock_stream, fcntl.LOCK_UN)
        lock_stream.close()
        for sig, handler in handlers.items():
            signal.signal(sig, handler)


if __name__ == "__main__":
    raise SystemExit(main())
