#!/usr/bin/env python3
"""Run pilot validation, CFD generation, and training within one wall-time budget."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from aerofoam_upt.campaign import _source_hashes, atomic_json
from aerofoam_upt.config import load_config
from aerofoam_upt.runner import _pid_start, case_lock_live


def _lock_owner_or_child_live(path: Path) -> bool:
    if not path.read_text().strip():
        return False
    try:
        data = json.loads(path.read_text())
    except (ValueError, OSError):
        return True
    if not isinstance(data, dict):
        return True
    if data.get("released") is True:
        return False
    if case_lock_live(path):
        return True
    child = data.get("child_pid")
    started = data.get("child_start")
    return bool(child and started is not None and _pid_start(int(child)) == started)


def _budget_times(plan: dict) -> tuple[float, float]:
    started, deadline = float(plan["started_epoch"]), float(plan["deadline_epoch"])
    if not math.isfinite(started) or not math.isfinite(deadline) or deadline <= started:
        raise ValueError("Budget start/deadline must be finite and deadline must follow start")
    return started, deadline


def _budget_parent(path: str | Path) -> dict:
    path = Path(path).resolve()
    content = path.read_bytes()
    started, deadline = _budget_times(json.loads(content))
    return {"path": str(path), "sha256": hashlib.sha256(content).hexdigest(),
            "started_epoch": started, "deadline_epoch": deadline}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/workflow.uav.yaml")
    parser.add_argument("--training-config", default="config/training.uav.yaml")
    parser.add_argument("--root", default="work/uav_run")
    parser.add_argument("--validation-root", default="work/uav_validation")
    parser.add_argument("--budget-plan", help="Inherit an existing pipeline plan's original absolute budget")
    args = parser.parse_args(argv)
    args.config = str(Path(args.config).resolve())
    args.training_config = str(Path(args.training_config).resolve())
    args.validation_root = str(Path(args.validation_root).resolve())
    project = Path(__file__).resolve().parents[1]
    cfg = load_config(args.config)
    root = Path(args.root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock = root / ".pipeline.lock"
    # Keep a stable inode: unlink/recreate of stale PID lock files lets two
    # simultaneous resumptions each believe they own the root.
    lock_stream = lock.open("a+")
    try:
        fcntl.flock(lock_stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if _lock_owner_or_child_live(lock):
            raise RuntimeError(f"A pipeline or its surviving child already owns {lock}")
    except (BlockingIOError, RuntimeError):
        lock_stream.close()
        raise

    def write_lock(child=None, released=False):
        data = {"owner_pid": os.getpid(), "owner_start": _pid_start(os.getpid()),
                "child_pid": child.pid if child is not None else None,
                "child_start": _pid_start(child.pid) if child is not None else None,
                "released": released}
        lock_stream.seek(0)
        lock_stream.truncate()
        json.dump(data, lock_stream)
        lock_stream.flush()

    write_lock()
    stop_requested = False
    process = None
    status = {"pid": os.getpid(), "stage": "initializing"}

    def update(stage, **extra):
        status.update(stage=stage, updated_utc=datetime.now(timezone.utc).isoformat(), **extra)
        atomic_json(root / "pipeline_status.json", status)
        print(json.dumps(status), flush=True)

    def request_stop(_signum, _frame):
        nonlocal stop_requested
        stop_requested = True

    handlers = {sig: signal.signal(sig, request_stop) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        provenance = {
            "configuration_sha256": hashlib.sha256(Path(args.config).read_bytes()).hexdigest(),
            "training_sha256": hashlib.sha256(Path(args.training_config).read_bytes()).hexdigest(),
            "source_sha256": _source_hashes(),
            "validation_root": str(Path(args.validation_root).resolve()),
            "campaign_root": cfg["project"]["root"],
        }
        plan_path = root / "pipeline_plan.json"
        if plan_path.exists():
            plan = json.loads(plan_path.read_text())
            if plan["provenance"] != provenance:
                raise RuntimeError("Pipeline inputs changed; use a new run root and revalidate")
            parent = plan.get("budget_parent")
            if args.budget_plan and (parent is None or str(Path(args.budget_plan).resolve()) != parent["path"]):
                raise RuntimeError("Resume budget parent differs; an existing run cannot replace its budget")
            if parent is not None:
                if _budget_parent(parent["path"]) != parent:
                    raise RuntimeError("Inherited budget parent changed since this run was created")
                if plan["started_epoch"] != parent["started_epoch"] or plan["deadline_epoch"] > parent["deadline_epoch"]:
                    raise RuntimeError("Saved run budget exceeds its inherited parent")
        else:
            run_started = time.time()
            maximum_hours = float(cfg["campaign"]["maximum_wall_hours"])
            if not math.isfinite(maximum_hours) or maximum_hours <= 0:
                raise ValueError("maximum_wall_hours must be finite and positive")
            parent = _budget_parent(args.budget_plan) if args.budget_plan else None
            if parent is not None and Path(parent["path"]) == plan_path:
                raise ValueError("A new run cannot inherit its own budget plan")
            started = parent["started_epoch"] if parent else run_started
            deadline = min(run_started + 3600 * maximum_hours,
                           parent["deadline_epoch"] if parent else float("inf"))
            plan = {"started_epoch": started, "provenance": provenance,
                    "run_started_epoch": run_started, "deadline_epoch": deadline}
            if parent is not None:
                plan["budget_parent"] = parent
            _budget_times(plan)
            atomic_json(plan_path, plan)
        _, deadline = _budget_times(plan)
        if stop_requested or time.time() >= deadline:
            update("stopped", reason="requested_stop_or_wall_time_budget")
            return 2
        gate = Path(args.validation_root).resolve() / "validation_gate.json"
        if Path(cfg["campaign"]["validation_gate"]).resolve() != gate:
            raise RuntimeError("Campaign validation_gate must match --validation-root/validation_gate.json")
        commands = [
            ("validation", [sys.executable, str(project / "scripts/run_validation.py"), "--config", args.config,
                            "--root", args.validation_root, "--jobs", str(cfg["campaign"]["jobs"])]),
            ("campaign_and_training", [sys.executable, str(project / "scripts/run_campaign.py"), "--config", args.config,
                                       "--training-config", args.training_config,
                                       "--deadline-epoch", str(deadline)]),
        ]
        for stage, command in commands:
            if stop_requested or time.time() >= deadline:
                update("stopped", reason="requested_stop_or_wall_time_budget")
                return 2
            update(stage, deadline_utc=datetime.fromtimestamp(deadline, timezone.utc).isoformat())
            with (root / f"{stage}.log").open("a") as log:
                # The child driver owns and stops its separate solver sessions.
                process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
                write_lock(process)
                update(stage, child_pid=process.pid)
                termination_sent = False
                while process.poll() is None:
                    if (stop_requested or time.time() >= deadline) and not termination_sent:
                        try:
                            process.send_signal(signal.SIGTERM)
                        except ProcessLookupError:
                            pass  # child exited between poll and signal
                        termination_sent = True
                        update("stopping", reason="requested_stop_or_wall_time_budget")
                    time.sleep(2)
                returncode = process.returncode
                process = None
                write_lock()
            if termination_sent:
                update("stopped", reason="requested_stop_or_wall_time_budget")
                return 2
            if returncode:
                update("needs_attention", failed_stage=stage, returncode=returncode,
                       log=str(root / f"{stage}.log"))
                return returncode
            if stage == "validation" and json.loads(gate.read_text()).get("pilot_accepted") is not True:
                raise RuntimeError("Validation did not pass; campaign withheld")
        receipt = json.loads((Path(cfg["project"]["root"]) / "campaign_status.json").read_text())
        if receipt.get("stage") != "complete":
            raise RuntimeError(f"Training remains incomplete: {receipt.get('stage')}")
        update("complete", training_output=receipt["training_output"])
        return 0
    except Exception as error:
        update("needs_attention", error=repr(error))
        raise
    finally:
        try:
            if process is not None and process.poll() is None:
                try:
                    process.send_signal(signal.SIGTERM)
                except ProcessLookupError:
                    pass
                # Both drivers bound their owned simulations and handle TERM.
                # Keep the owner alive until its subprocess cleanup completes.
                process.wait()
        finally:
            write_lock(process if process is not None and process.poll() is None else None,
                       released=process is None or process.poll() is not None)
            fcntl.flock(lock_stream, fcntl.LOCK_UN)
            lock_stream.close()
            for sig, handler in handlers.items():
                signal.signal(sig, handler)


if __name__ == "__main__":
    raise SystemExit(main())
