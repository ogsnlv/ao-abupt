from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from .config import ensure_project_dirs
from .qc import evaluate_case, write_qc_report

DEFAULT_CASE_TIMEOUT_SECONDS = 7200


def _pid_start(pid: int) -> str | None:
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19]
    except (FileNotFoundError, PermissionError, IndexError):
        return None


def _session_members(session_id: int) -> list[int]:
    members = []
    for path in Path("/proc").glob("[0-9]*/stat"):
        try:
            fields = path.read_text().rsplit(")", 1)[1].split()
            if int(fields[3]) == session_id and fields[0] != "Z":
                members.append(int(path.parent.name))
        except (FileNotFoundError, PermissionError, IndexError, ValueError):
            continue
    return members


def _owned_sessions() -> set[int]:
    sessions = set()
    for path in Path("/proc").glob("[0-9]*/stat"):
        try:
            fields = path.read_text().rsplit(")", 1)[1].split()
            if int(fields[1]) == os.getpid() and int(fields[3]) == int(path.parent.name):
                sessions.add(int(path.parent.name))
        except (OSError, ValueError, IndexError):
            continue
    return sessions


def terminate_session(session_id: int, grace_seconds: float = 10) -> None:
    """Terminate only descendants in our dedicated session, including MPI groups."""
    for pid in _session_members(session_id):
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    deadline = time.monotonic() + grace_seconds
    while time.monotonic() < deadline and _session_members(session_id):
        time.sleep(.1)
    for pid in _session_members(session_id):
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def case_lock_live(path: Path) -> bool:
    """A detached Allrun/MPI group can survive the Python process that owns it."""
    if not path.exists():
        return False
    try:
        data = json.loads(path.read_text())
        if isinstance(data, int):  # Older locks held only the parent PID.
            os.kill(data, 0)
            return True
        if _pid_start(int(data["owner_pid"])) == data["owner_start"]:
            return True
        if data.get("child_session"):
            return bool(_session_members(int(data["child_session"])))
        if data.get("child_pgid"):
            os.killpg(int(data["child_pgid"]), 0)
            return True
    except ProcessLookupError:
        return False
    except (ValueError, KeyError, PermissionError, json.JSONDecodeError):
        return True  # Unknown ownership must not cause an automatic restart.
    return False


def _write_case_lock(path: Path, child: subprocess.Popen | None = None):
    data = {"owner_pid": os.getpid(), "owner_start": _pid_start(os.getpid()),
            "child_pgid": child.pid if child is not None else None,
            "child_session": child.pid if child is not None else None}
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data))
    temporary.replace(path)


def save_manifest(frame: pd.DataFrame, path: Path) -> None:
    temporary = path.with_suffix(".csv.tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def record_result(frame: pd.DataFrame, index: int, result: dict[str, Any]) -> None:
    if "qc_passed" not in frame:
        frame["qc_passed"] = pd.Series(pd.NA, index=frame.index, dtype="boolean")
    else:
        frame["qc_passed"] = frame["qc_passed"].astype("boolean")
    qc = result["qc"]
    frame.loc[index, "status"] = "complete" if qc.get("passed") else "failed"
    frame.loc[index, "workflow_returncode"] = result["returncode"]
    frame.loc[index, "qc_passed"] = bool(qc.get("passed"))
    frame.loc[index, "elapsed_seconds"] = float(result.get("elapsed_seconds", 0))
    for key in ("cl", "cd", "cm"):
        if qc.get(key):
            frame.loc[index, key] = qc[key]["mean"]


def _archive_run_outputs(case_dir: Path) -> None:
    """Keep old evidence but prevent RunFunctions from silently skipping a retry."""
    outputs = []
    for path in case_dir.iterdir():
        try:
            numeric_output = float(path.name) > 0
        except ValueError:
            numeric_output = False
        if numeric_output or path.name.startswith(("processor", "log.", "workflow.")) or path.name in {"VTK", "postProcessing", "qc.json"}:
            outputs.append(path)
    if outputs:
        archive = case_dir / "attempts" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        archive.mkdir(parents=True)
        for path in outputs:
            path.rename(archive / path.name)


def _run_one(
    case_dir_str: str, cfg: dict[str, Any], force: bool, stream: bool = False
) -> dict[str, Any]:
    case_dir = Path(case_dir_str)
    qc_path = case_dir / "qc.json"
    if qc_path.exists() and not force:
        previous = json.loads(qc_path.read_text(encoding="utf-8"))
        if previous.get("passed") is True:
            return {"case_dir": case_dir_str, "returncode": 0, "qc": previous, "skipped": True}

    lock_path = case_dir / ".running"
    if lock_path.exists() and not case_lock_live(lock_path):
        lock_path.unlink()
    try:
        lock_fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.close(lock_fd)
        _write_case_lock(lock_path)
    except FileExistsError:
        return {
            "case_dir": case_dir_str,
            "returncode": 99,
            "qc": {"passed": False, "reasons": ["case_locked"]},
            "skipped": True,
        }

    started = time.monotonic()
    timeout = float(cfg["solver"].get("case_timeout_seconds", DEFAULT_CASE_TIMEOUT_SECONDS))
    process = None
    try:
        # Passed cases returned above; stale logs would make RunFunctions skip every step.
        if force or any(case_dir.glob("log.*")):
            _archive_run_outputs(case_dir)
        if stream:
            process = subprocess.Popen(
                ["./Allrun"], cwd=case_dir, text=True, stdout=subprocess.PIPE,
                stderr=subprocess.PIPE, bufsize=1, start_new_session=True,
            )
            _write_case_lock(lock_path, process)

            def forward(source: Any, destination: Any, log: Any) -> None:
                for line in source:
                    destination.write(line)
                    destination.flush()
                    log.write(line)
                    log.flush()

            with (case_dir / "workflow.stdout.log").open("w", encoding="utf-8") as stdout_log, (
                case_dir / "workflow.stderr.log"
            ).open("w", encoding="utf-8") as stderr_log:
                threads = [
                    threading.Thread(target=forward, args=(process.stdout, sys.stdout, stdout_log)),
                    threading.Thread(target=forward, args=(process.stderr, sys.stderr, stderr_log)),
                ]
                for thread in threads:
                    thread.start()
                try:
                    returncode = process.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    terminate_session(process.pid)
                    process.wait()
                    returncode = 124
                for thread in threads:
                    thread.join()
        else:
            with (case_dir / "workflow.stdout.log").open("w") as stdout_log, (case_dir / "workflow.stderr.log").open("w") as stderr_log:
                process = subprocess.Popen(["./Allrun"], cwd=case_dir, stdout=stdout_log,
                                           stderr=stderr_log, start_new_session=True)
                _write_case_lock(lock_path, process)
                try:
                    returncode = process.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    terminate_session(process.pid)
                    process.wait()
                    returncode = 124
        report = evaluate_case(case_dir, cfg)
        report["workflow_returncode"] = returncode
        report["elapsed_seconds"] = time.monotonic() - started
        if returncode == 124:
            report["reasons"].append("case_time_limit")
        if returncode != 0:
            report["reasons"].append("workflow_nonzero_exit")
            report["passed"] = False
        write_qc_report(case_dir, report)
        return {
            "case_dir": case_dir_str,
            "returncode": returncode,
            "qc": report,
            "skipped": False,
            "elapsed_seconds": report["elapsed_seconds"],
        }
    finally:
        if process is not None and process.poll() is None:
            terminate_session(process.pid)
            process.wait()
        lock_path.unlink(missing_ok=True)


def run_cases(
    cfg: dict[str, Any],
    split: str | None = None,
    jobs: int = 1,
    limit: int | None = None,
    force: bool = False,
    stream: bool = False,
) -> Path:
    paths = ensure_project_dirs(cfg)
    manifest_path = paths["manifests"] / "cases.csv"
    frame = pd.read_csv(manifest_path)
    selected = frame[frame["status"].isin(["case_created", "failed", "complete"])]
    if split is not None:
        selected = selected[selected["split"] == split]
    if limit is not None:
        selected = selected.head(limit)
    if selected.empty:
        raise ValueError("No created cases match the requested filters")

    tasks = [(int(index), str(row["case_dir"])) for index, row in selected.iterrows()]
    if jobs <= 1:
        for index, case_dir in tasks:
            record_result(frame, index, _run_one(case_dir, cfg, force, stream))
            save_manifest(frame, manifest_path)
    else:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            future_map = {
                pool.submit(_run_one, case_dir, cfg, force, stream): index for index, case_dir in tasks
            }
            for future in as_completed(future_map):
                record_result(frame, future_map[future], future.result())
                save_manifest(frame, manifest_path)
    return manifest_path


def collect_qc(
    cfg: dict[str, Any],
    split: str | None = None,
    limit: int | None = None,
) -> Path:
    """Evaluate cases already executed externally, e.g. by a SLURM array."""
    paths = ensure_project_dirs(cfg)
    manifest_path = paths["manifests"] / "cases.csv"
    frame = pd.read_csv(manifest_path)
    selected = frame[frame["case_dir"].notna() & (frame["status"] != "extracted")]
    if split is not None:
        selected = selected[selected["split"] == split]
    if limit is not None:
        selected = selected.head(limit)

    for index, row in selected.iterrows():
        case_dir = Path(row["case_dir"])
        report = evaluate_case(case_dir, cfg)
        write_qc_report(case_dir, report)
        record_result(frame, index, {"qc": report, "returncode": 0})
        save_manifest(frame, manifest_path)
    return manifest_path
