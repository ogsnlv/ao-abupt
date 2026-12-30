"""Bounded, resumable CFD campaign followed by training on accepted samples."""
from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import time
import zipfile
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from itertools import product
from pathlib import Path
from queue import Empty, SimpleQueue

import numpy as np
import pandas as pd
import yaml

from .case import render_case
from .config import config_sha256, ensure_project_dirs, load_config, read_config
from .dataset import (
    CONDITION_COLUMNS,
    IDENTITY_COLUMNS,
    coverage_binning,
    pack_dataset,
    training_support,
    verify_file,
)
from .doe import generate_manifest
from .extract import extract_case
from .mesh import build_meshes
from .physics import FLOW_CONVENTION, solver_family_metadata
from .prepare import prepare_airfoils
from .runner import (
    _owned_sessions,
    _run_one,
    case_lock_live,
    record_result,
    save_manifest,
    terminate_session,
)
from .validation import verify_validation_gate


def atomic_json(path: Path, data: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def _coverage_counts(frame: pd.DataFrame) -> dict:
    status = frame.status
    masks = {
        "planned": np.ones(len(frame), dtype=bool),
        "attempted": ~status.isin(["planned", "case_created"]),
        "accepted": status == "extracted",
        "failed": status.isin(["failed", "extraction_failed", "mesh_failed"]),
        "unattempted": status.isin(["planned", "case_created"]),
        "pending_after_attempt": status.isin(["running", "complete"]),
        "mesh_failed": status == "mesh_failed",
        "cfd_attempted": status.isin(["running", "complete", "extracted", "failed", "extraction_failed"]),
    }
    return {
        "case_counts": {key: int(np.count_nonzero(mask)) for key, mask in masks.items()},
        "geometry_counts": {key: int(frame.loc[mask, "airfoil_id"].nunique()) for key, mask in masks.items()},
        "group_counts": {key: int(frame.loc[mask, "geometry_group"].nunique()) for key, mask in masks.items()},
    }


def campaign_coverage(frame: pd.DataFrame, binning: dict, gate: dict, options: dict | None = None) -> dict:
    """Report accepted-case support without equating it with envelope accuracy."""
    required = {"case_id", "airfoil_id", "geometry_group", "split", "status", "mach", *binning["bin_order"]}
    if not required.issubset(frame.columns) or frame[list(required)].isna().any().any():
        raise ValueError("Coverage requires complete case, geometry, split, status and condition metadata")
    if frame.case_id.duplicated().any():
        raise ValueError("Duplicate cases in coverage manifest")
    known = {"planned", "case_created", "running", "complete", "extracted", "failed", "extraction_failed", "mesh_failed"}
    if not set(frame.status).issubset(known):
        raise ValueError("Unknown case status in coverage manifest")
    splits = ("train", "validation", "test")
    if not set(frame.split).issubset(splits):
        raise ValueError("Unknown split in coverage manifest")
    indices = []
    for name in binning["bin_order"]:
        edges = np.asarray(binning["axes"][name]["edges"], dtype=float)
        values = frame[name].to_numpy(dtype=float)
        if not np.isfinite(values).all() or np.any(values < edges[0]) or np.any(values > edges[-1]):
            raise ValueError(f"Manifest {name} lies outside predeclared coverage bounds")
        indices.append(np.minimum(np.searchsorted(edges, values, side="right") - 1, len(edges) - 2))
    bins, unsupported, unplanned = [], [], []
    unsupported_by_split = {split: [] for split in splits}
    for coordinates in product(*(range(binning["axes"][name]["bins"]) for name in binning["bin_order"])):
        bin_id = "_".join(f"{name}:{value}" for name, value in zip(binning["bin_order"], coordinates))
        mask = np.ones(len(frame), dtype=bool)
        bounds = {}
        for name, index, assigned in zip(binning["bin_order"], coordinates, indices):
            mask &= assigned == index
            bounds[name] = binning["axes"][name]["edges"][index:index + 2]
        subset = frame.loc[mask]
        counts = _coverage_counts(subset)
        by_split = {split: _coverage_counts(subset[subset.split == split]) for split in splits}
        planned, accepted = counts["case_counts"]["planned"], counts["case_counts"]["accepted"]
        no_support = planned > 0 and accepted == 0
        if no_support:
            unsupported.append(bin_id)
        if planned == 0:
            unplanned.append(bin_id)
        for split, summary in by_split.items():
            if summary["case_counts"]["planned"] and not summary["case_counts"]["accepted"]:
                unsupported_by_split[split].append(bin_id)
        bins.append({"bin_id": bin_id, "indices": list(coordinates), "bounds": bounds,
                     **counts, "by_split": by_split, "unsupported_planned_bin": no_support,
                     "no_planned_samples": planned == 0})
    good = frame[frame.status == "extracted"]
    return {
        "schema_version": 2, "generated_utc": datetime.now(timezone.utc).isoformat(),
        "training_support": training_support(good, binning, options or {}),
        "planned_counts": frame.groupby("split").size().to_dict(),
        "accepted_counts": good.groupby("split").size().to_dict(),
        "status_counts": frame.status.value_counts().to_dict(),
        "accepted_ranges": {key: [float(good[key].min()), float(good[key].max())] if len(good) else None
                            for key in ("reynolds", "mach", "alpha_deg", "turbulence_intensity")},
        "counts": _coverage_counts(frame),
        "by_split": {split: _coverage_counts(frame[frame.split == split]) for split in splits},
        "joint_condition_coverage": {
            "binning": binning, "bins": bins,
            "unsupported_planned_bins": unsupported, "unplanned_bins": unplanned,
            "unsupported_planned_bins_by_split": unsupported_by_split,
            "binning_sha256": hashlib.sha256(json.dumps(binning, sort_keys=True, allow_nan=False).encode()).hexdigest(),
        },
        "count_definitions": {
            "planned": "All cases in the original design, regardless of current status.",
            "attempted": "Workflow attempted: includes mesh_failed and all CFD-attempted statuses.",
            "accepted": "Status extracted: passed CFD QC and verified extraction.",
            "failed": "failed, extraction_failed or mesh_failed; never zero-filled labels.",
            "unattempted": "planned or case_created; no recorded CFD attempt or mesh failure.",
            "pending_after_attempt": "running or complete; no accepted extraction or terminal failure yet.",
            "group_counts": "Unique geometry groups in each category; groups may occupy multiple bins/categories.",
        },
        "limitations": [
            "Accuracy on accepted held-out cases is conditional on CFD QC and extraction success, not full mission-envelope accuracy.",
            "Unsupported planned bins have no accepted samples; unplanned bins were never sampled by this design.",
            "A supported aggregate bin does not establish coverage for every geometry or every condition inside the bin.",
            "These bins are reporting categories and introduce no new training-acceptance threshold.",
        ],
        "failures_are_excluded_not_zero_filled": True, "pilot_validation": gate,
    }


SOURCE_IDENTITY_SCHEMA_VERSION = 2


def _source_snapshot_files() -> list[Path]:
    project = Path(__file__).resolve().parents[2]
    files = []
    for directory in ("src", "ab_upt", "scripts", "config", "tests"):
        files.extend(path for path in (project / directory).rglob("*")
                     if path.is_file() and (path.suffix in {".py", ".sh", ".yaml", ".json"}
                                            or path.name in {"LICENSE", "Notice"}
                                            or path.is_relative_to(project / "tests/fixtures")))
    files.extend(project / name for name in ("pyproject.toml", "requirements.lock.txt", "README.md", "LICENSE", "NOTICE"))
    return files


def _source_snapshot_hashes() -> dict:
    project = Path(__file__).resolve().parents[2]
    return {str(path.relative_to(project)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(_source_snapshot_files())}


def _cfd_source_hashes() -> dict:
    """CFD implementation and runtime inputs; merged config/references are separate."""
    project = Path(__file__).resolve().parents[2]
    files = list((project / "src/ao_abupt").rglob("*.py"))
    files.extend(project / name for name in (
        "scripts/run_validation.py", "scripts/run_campaign.py", "scripts/run_pipeline.py",
        "scripts/environment.sh", "scripts/with_environment.sh", "scripts/install_openfoam.py",
    ))
    hashes = {str(path.relative_to(project)): hashlib.sha256(path.read_bytes()).hexdigest()
              for path in sorted(files)}
    # Model/tooling pins cannot alter CFD; retain the full lock in the archive.
    runtime_packages = ("numpy==", "scipy==", "pandas==", "pyyaml==", "python-dateutil==", "six==")
    pins = sorted(line.strip() for line in (project / "requirements.lock.txt").read_text().splitlines()
                  if line.lower().startswith(runtime_packages))
    hashes["requirements.lock.txt:CFD-runtime"] = hashlib.sha256("\n".join(pins).encode()).hexdigest()
    return hashes


def _training_source_hashes() -> dict:
    """Training/model implementation, shared dataset readers and pinned dependencies."""
    project = Path(__file__).resolve().parents[2]
    files = [path for path in (project / "ab_upt").rglob("*")
             if path.is_file() and (path.suffix in {".py", ".json"}
                                    or path.name in {"LICENSE", "Notice"})]
    files.extend(project / name for name in (
        "scripts/train_model.py", "src/ao_abupt/__init__.py", "src/ao_abupt/dataset.py",
        "src/ao_abupt/config.py", "src/ao_abupt/physics.py", "src/ao_abupt/geometry_catalog.py",
        "pyproject.toml", "requirements.lock.txt",
    ))
    return {str(path.relative_to(project)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(files)}


def _validation_reference_hashes() -> dict:
    from .validation import _reference_inputs
    project = Path(__file__).resolve().parents[2]
    return _reference_inputs(project / "data/reference/uiuc_e387_vol4")[1]


def _snapshot_sources(root: Path) -> dict:
    project = Path(__file__).resolve().parents[2]
    files = _source_snapshot_files()
    hashes = {}
    with zipfile.ZipFile(root / "source_snapshot.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(files):
            relative = str(path.relative_to(project))
            data = path.read_bytes()
            hashes[relative] = hashlib.sha256(data).hexdigest()
            archive.writestr(relative, data)
    return hashes


def _prune_transient_outputs(case: Path) -> None:
    """Remove only reproducible outputs of this accepted, extracted case."""
    removed = []
    for path in case.iterdir():
        try:
            is_time = float(path.name) > 0
        except ValueError:
            is_time = False
        if path.is_dir() and not path.is_symlink() and (
            is_time or path.name == "VTK" or path.name.startswith("processor")
        ):
            shutil.rmtree(path)
            removed.append(path.name)
    atomic_json(case / "raw_output_cleanup.json", {
        "removed": sorted(removed), "reason": "QC-accepted fields stored in verified NPZ; raw storage disabled",
        "retained": ["initial conditions", "dictionaries", "mesh link", "solver logs", "force histories", "yPlus histories", "QC"],
    })


def _case_job(row: dict, cfg: dict, deadline: float, retain_raw: bool) -> dict:
    paths = ensure_project_dirs(cfg)
    case = paths["cases"] / str(row["case_id"])
    if not case.exists():
        render_case(row, case, paths["meshes"] / str(row["airfoil_id"]), cfg)
    else:
        metadata = json.loads((case / "case.json").read_text())
        required = {**{key: str(row[key]) for key in IDENTITY_COLUMNS},
                    "flow_convention": FLOW_CONVENTION,
                    "turbulence_model": cfg["solver"]["turbulence_model"],
                    **solver_family_metadata(cfg["solver"]["family"])}
        if (any(metadata.get(key) != value for key, value in required.items())
                or any(not math.isclose(metadata.get(key, math.nan), row[key], rel_tol=1e-12, abs_tol=1e-14)
                       for key in CONDITION_COLUMNS)):
            raise RuntimeError(f"Existing case identity/fidelity mismatch: {case}")
        lock = case / ".running"
        if lock.exists():
            if case_lock_live(lock):
                raise RuntimeError(f"Case remains owned by a live process group: {case}")
            lock.unlink()
    # _run_one reuses a passed run and archives any interrupted or failed attempt.
    result = _run_one(str(case), cfg, force=False, deadline=deadline)
    if result["qc"].get("passed"):
        target = paths["results"] / f"{row['case_id']}.npz"
        try:
            report = extract_case(case, target, cfg)
            # Verify the new file before any optional raw-output cleanup.
            with np.load(target, allow_pickle=False) as sample:
                accepted = sample["qc_passed"]
                if accepted.dtype.kind != "b" or accepted.shape != () or accepted.item() is not True:
                    raise RuntimeError("Serialized sample did not pass QC")
                for key in sample.files:
                    if np.issubdtype(sample[key].dtype, np.number) and not np.isfinite(sample[key]).all():
                        raise RuntimeError(f"Serialized field {key} is nonfinite")
            digest = report["result_sha256"]
            verified = dict(row, **report["reference_coefficients"], result_sha256=digest)
            verify_file(target, verified, {**solver_family_metadata(cfg["solver"]["family"]),
                                           "turbulence_model": cfg["solver"]["turbulence_model"]})
            result["extraction"] = report
            result["result_path"] = str(target.resolve())
            result["result_sha256"] = digest
            result["prune_raw"] = not retain_raw
        except Exception as error:  # noqa: BLE001 - retain the raw case on any extraction error
            result["extraction_error"] = repr(error)
    return result


def _case_limit_reached(completed: int, failures: int, streak: int, options: dict) -> bool:
    attempts = completed + failures
    return (streak >= int(options.get("stop_after_consecutive_failures", 6))
            or (attempts >= 30 and failures / attempts > float(options.get("maximum_fail_fraction", .3))))


def _failure_history(frame: pd.DataFrame, options: dict) -> tuple[int, int, int, bool]:
    """Replay committed outcomes, including a threshold crossed before successful jobs drained."""
    terminal = frame.status.isin(["extracted", "failed", "extraction_failed"])
    if "completion_order" not in frame:
        # A prepopulated all-success set has an unambiguous failure history.
        if (terminal & (frame.status != "extracted")).any():
            raise RuntimeError("Failure history lacks completion order. Review it and use a fresh campaign root.")
        frame["completion_order"] = pd.Series(pd.NA, index=frame.index, dtype="Int64")
        frame.loc[terminal, "completion_order"] = np.arange(1, terminal.sum() + 1)
    else:
        frame["completion_order"] = frame["completion_order"].astype("Int64")
    if (not frame.completion_order.notna().equals(terminal)
            or sorted(frame.completion_order.dropna()) != list(range(1, terminal.sum() + 1))):
        raise RuntimeError("Campaign completion order disagrees with terminal cases")
    completed = failures = streak = 0
    halted = False
    for outcome in frame.loc[terminal].sort_values("completion_order").status:
        if outcome == "extracted":
            completed += 1
            streak = 0
        else:
            failures += 1
            streak += 1
        halted |= _case_limit_reached(completed, failures, streak, options)
    return completed, failures, streak, halted


def run_campaign(config_path: str, training_config: str | None = None,
                 deadline_epoch: float | None = None,
                 stopped: Callable[[], bool] | None = None) -> dict:
    """Standalone runs stop on SIGTERM/SIGINT; an embedding driver passes `stopped` instead."""
    cfg = load_config(config_path)
    paths = ensure_project_dirs(cfg)
    options = cfg.get("campaign", {})
    status_path = paths["root"] / "campaign_status.json"
    plan_path = paths["root"] / "campaign_plan.json"
    lock_path = paths["root"] / ".campaign.lock"
    status = {"stage": "initializing", "pid": os.getpid()}
    signalled = False

    def stop_requested() -> bool:
        return signalled or (stopped is not None and stopped())

    def update(stage: str, **extra):
        status.update(stage=stage, updated_utc=datetime.now(timezone.utc).isoformat(), **extra)
        atomic_json(status_path, status)
        print(json.dumps(status, allow_nan=False), flush=True)

    def stop(signum, _frame):
        nonlocal signalled
        signalled = True

    # The kernel releases flock when its owner dies, so stale or empty lock files never block.
    lock_stream = lock_path.open("a+")
    try:
        fcntl.flock(lock_stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock_stream.close()
        raise RuntimeError(f"Another campaign process owns {lock_path}") from None
    lock_stream.truncate(0)
    lock_stream.write(str(os.getpid()))
    lock_stream.flush()
    previous_handlers = {} if stopped is not None else {
        sig: signal.signal(sig, stop) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        if os.environ.get("WM_PROJECT_VERSION") != "v2512":
            raise RuntimeError("Source scripts/environment.sh for the pinned OpenCFD toolchain")
        if deadline_epoch is not None and not math.isfinite(deadline_epoch):
            raise ValueError("Campaign deadline must be finite")
        gate_path = Path(options["validation_gate"])
        gate = json.loads(gate_path.read_text())
        if gate.get("schema_version") != SOURCE_IDENTITY_SCHEMA_VERSION:
            raise RuntimeError("Unsupported validation gate schema; use a new validation root and revalidate")
        if gate.get("pilot_accepted") is not True:
            raise RuntimeError("Pilot validation has not passed; refusing a large CFD campaign")
        config_hash = config_sha256(config_path)
        if gate.get("base_config_sha256") != config_hash:
            raise RuntimeError("Validation gate does not match the campaign configuration")
        cfd_sources = _cfd_source_hashes()
        if gate.get("cfd_source_sha256") != cfd_sources:
            raise RuntimeError("CFD source changed since pilot validation; revalidate before launching CFD")
        if gate.get("reference_sha256") != _validation_reference_hashes():
            raise RuntimeError("Validation reference inputs changed; use a new validation root and revalidate")
        verify_validation_gate(config_path, gate_path, gate)
        training_hash = hashlib.sha256(Path(training_config).read_bytes()).hexdigest() if training_config else None
        training_sources = _training_source_hashes() if training_config else None
        binning = coverage_binning(cfg)
        if plan_path.exists():
            plan = json.loads(plan_path.read_text())
            if plan.get("schema_version") != SOURCE_IDENTITY_SCHEMA_VERSION:
                raise RuntimeError("Unsupported campaign plan schema; use a new work root and revalidate")
            if plan["configuration_sha256"] != config_hash:
                raise RuntimeError("Campaign config changed; use a new work root")
            if plan.get("cfd_source_sha256") != cfd_sources:
                raise RuntimeError("CFD source changed; use a new work root and revalidate")
            if (plan.get("training_source_sha256") != training_sources
                    or plan.get("training_configuration_sha256") != training_hash):
                raise RuntimeError("Training source or configuration changed since campaign plan; use a new work root")
            if plan.get("coverage_binning") != binning:
                raise RuntimeError("Predeclared campaign coverage bins changed; use a new work root")
        else:
            started = time.time()
            plan = {
                "schema_version": SOURCE_IDENTITY_SCHEMA_VERSION,
                "started_epoch": started,
                "deadline_epoch": min(started + 3600 * float(options.get("maximum_wall_hours", 168)),
                                      deadline_epoch if deadline_epoch is not None else float("inf")),
                "configuration_sha256": config_hash,
                "validation_gate": gate,
                "cfd_source_sha256": cfd_sources,
                "training_source_sha256": training_sources,
                "source_snapshot_sha256": _snapshot_sources(paths["root"]),
                "openfoam_version": os.environ.get("WM_PROJECT_VERSION"),
                "training_config": training_config,
                "training_configuration_sha256": training_hash,
                "coverage_binning": binning,
            }
            atomic_json(plan_path, plan)
            (paths["root"] / "workflow_config.yaml").write_text(yaml.safe_dump(read_config(config_path), sort_keys=False))
        deadline = plan["deadline_epoch"]
        if deadline_epoch is not None:
            deadline = min(deadline, deadline_epoch)
        if not math.isfinite(deadline):
            raise ValueError("Campaign deadline must be finite")
        if deadline != plan["deadline_epoch"]:
            plan["deadline_epoch"] = deadline
            atomic_json(plan_path, plan)
        if plan.get("stop_reason") == "excessive_case_failures":
            status["stop_reason"] = plan["stop_reason"]
            raise RuntimeError("Campaign failed its acceptance-rate gate. Investigate and use a fresh campaign root.")
        reserve_hours = float(options.get("training_reserve_hours", 0)) if training_config else 0.0
        if not 0 <= reserve_hours < float(options.get("maximum_wall_hours", 168)):
            raise ValueError("training_reserve_hours must be nonnegative and less than maximum_wall_hours")
        cfd_deadline = deadline - 3600 * reserve_hours
        update("preparing_geometry", deadline_utc=datetime.fromtimestamp(deadline, timezone.utc).isoformat(),
               cfd_deadline_utc=datetime.fromtimestamp(cfd_deadline, timezone.utc).isoformat())
        prepare_airfoils(cfg)
        manifest_path = generate_manifest(cfg)
        frame = pd.read_csv(manifest_path, dtype={"case_id": str, "airfoil_id": str, "family_group": str},
                            float_precision="round_trip")
        for column in ("case_dir", "result_path", "result_sha256", "extraction_error", "mesh_error", "qc_reasons"):
            frame[column] = frame[column].astype(object) if column in frame else pd.Series(None, index=frame.index, dtype=object)
        atomic_json(paths["dataset"] / "coverage.json", campaign_coverage(frame, binning, gate, options))
        completed, failures, consecutive_failures, halted = _failure_history(frame, options)

        def latch_failure_stop():
            status["stop_reason"] = plan["stop_reason"] = "excessive_case_failures"
            plan["failure_stop"] = {"completed": completed, "failures": failures,
                                    "consecutive_failures": consecutive_failures}
            atomic_json(plan_path, plan)

        if halted:
            latch_failure_stop()
            raise RuntimeError("Saved results breached the acceptance-rate gate. Review before a fresh campaign.")
        update("building_meshes", total_cases=len(frame), total_geometries=int(frame.airfoil_id.nunique()))
        for airfoil_id in sorted(frame.airfoil_id.unique()):
            pending = (frame.airfoil_id == airfoil_id) & frame.status.isin(["planned", "case_created", "running", "complete"])
            if not pending.any():
                continue
            if stop_requested() or time.time() >= cfd_deadline:
                break
            try:
                build_meshes(cfg, execute=True, airfoil_ids={airfoil_id}, stopped=stop_requested,
                             timeout_seconds=max(1, min(float(cfg["mesh"].get("timeout_seconds", 300)), cfd_deadline - time.time())))
            except Exception as error:  # noqa: BLE001 - record rejected geometries and apply the mesh gate
                if stop_requested() or time.time() >= cfd_deadline:
                    break
                frame.loc[pending, "status"] = "mesh_failed"
                frame.loc[pending, "mesh_error"] = repr(error)
                save_manifest(frame, manifest_path)
                update("building_meshes", last_mesh_failure={"airfoil_id": airfoil_id, "error": repr(error)})
        atomic_json(paths["dataset"] / "coverage.json", campaign_coverage(frame, binning, gate, options))
        mesh_failure_fraction = int((frame.status == "mesh_failed").sum()) / max(len(frame), 1)
        if mesh_failure_fraction > float(options.get("maximum_mesh_fail_fraction", .15)):
            raise RuntimeError(f"Too many geometry meshes rejected: {mesh_failure_fraction:.1%}")
        # Geometry diversity and all splits are covered early, even if the time
        # budget prevents reaching every condition index.
        pending = frame[frame.status.isin(["planned", "case_created", "running", "complete"])].copy()
        pending["schedule_key"] = [hashlib.sha256((str(cfg["project"]["random_seed"]) + a).encode()).hexdigest() for a in pending.airfoil_id]
        schedule = iter(pending.sort_values(["condition_index", "schedule_key"]).index)
        jobs = max(1, int(options.get("jobs", 3)))
        in_flight = {}
        exhausted = False
        finished = SimpleQueue()
        retained = set(options.get("retain_raw_case_ids", []))
        minimum_disk = float(options.get("minimum_free_disk_gb", 35)) * 1024**3
        update("running_cfd", accepted_cases=completed, failed_cases=failures)
        with ThreadPoolExecutor(max_workers=jobs) as executor:
            while in_flight or not exhausted:
                while len(in_flight) < jobs and not exhausted and not stop_requested() and finished.empty():
                    if time.time() >= cfd_deadline:
                        exhausted = True
                        status["stop_reason"] = "cfd_wall_time_budget"
                        break
                    if shutil.disk_usage(paths["root"]).free < minimum_disk:
                        exhausted = True
                        status["stop_reason"] = "disk_reserve"
                        break
                    try:
                        index = next(schedule)
                    except StopIteration:
                        exhausted = True
                        break
                    row = frame.loc[index].to_dict()
                    frame.loc[index, "case_dir"] = str(paths["cases"] / row["case_id"])
                    frame.loc[index, "status"] = "running"
                    save_manifest(frame, manifest_path)
                    retain = bool(cfg["postprocess"].get("store_raw_openfoam_case", False)) or row["case_id"] in retained
                    future = executor.submit(_case_job, row, cfg, cfd_deadline, retain)
                    in_flight[future] = index
                    future.add_done_callback(finished.put)
                if stop_requested():
                    exhausted = True
                    for session in _owned_sessions():  # running Allrun sessions
                        terminate_session(session, grace_seconds=2)
                if not in_flight:
                    break
                try:
                    future = finished.get(timeout=1)
                except Empty:
                    continue
                index = in_flight.pop(future)
                result = {}
                try:
                    result = future.result()
                    budget_timeout = "cfd_wall_time_budget" in result["qc"].get("reasons", ())
                    if budget_timeout:
                        exhausted = True
                        status.setdefault("stop_reason", "cfd_wall_time_budget")
                    if (stop_requested() or budget_timeout) and "extraction" not in result:
                        frame.loc[index, "status"] = "case_created"  # stopped, not failed; rerun on resume
                        save_manifest(frame, manifest_path)
                        continue
                    record_result(frame, index, result)
                    frame.loc[index, "qc_reasons"] = json.dumps(result["qc"].get("reasons", []))
                    if "extraction" in result:
                        frame.loc[index, "status"] = "extracted"
                        frame.loc[index, "result_path"] = result["result_path"]
                        frame.loc[index, "result_sha256"] = result["result_sha256"]
                        for coefficient, value in result["extraction"]["reference_coefficients"].items():
                            frame.loc[index, coefficient] = value
                        completed += 1
                        consecutive_failures = 0
                    else:
                        failures += 1
                        consecutive_failures += 1
                        if "extraction_error" in result:
                            frame.loc[index, "status"] = "extraction_failed"
                            frame.loc[index, "extraction_error"] = result["extraction_error"]
                except Exception as error:  # noqa: BLE001 - commit worker failures before draining other jobs
                    if stop_requested():
                        frame.loc[index, "status"] = "case_created"
                        save_manifest(frame, manifest_path)
                        continue
                    frame.loc[index, "status"] = "failed"
                    frame.loc[index, "extraction_error"] = repr(error)
                    failures += 1
                    consecutive_failures += 1
                frame.loc[index, "completion_order"] = completed + failures
                save_manifest(frame, manifest_path)
                if not plan.get("stop_reason") and _case_limit_reached(
                        completed, failures, consecutive_failures, options):
                    exhausted = True
                    latch_failure_stop()
                # Commit the sample path/hash/status before discarding any
                # raw outputs: a crash always leaves a recoverable state.
                if frame.loc[index, "status"] == "extracted" and result.get("prune_raw"):
                    _prune_transient_outputs(Path(frame.loc[index, "case_dir"]))
                update("running_cfd", accepted_cases=completed, failed_cases=failures,
                       active_cases=len(in_flight), consecutive_failures=consecutive_failures,
                       last_case=str(frame.loc[index, "case_id"]),
                       counts=frame.status.value_counts().to_dict())
        # Interrupted cases bypass the completion update above.
        status.update(active_cases=0, counts=frame.status.value_counts().to_dict())
        coverage = campaign_coverage(frame, binning, gate, options)
        atomic_json(paths["dataset"] / "coverage.json", coverage)
        if stop_requested():
            update("stopped", stop_reason="requested_process_stop")
            return status
        if plan.get("stop_reason") == "excessive_case_failures":
            raise RuntimeError("Campaign failed its acceptance-rate gate. Training withheld pending investigation.")
        support = coverage["training_support"]
        if not support["passed"]:
            raise RuntimeError("Training withheld. " + ". ".join(support["reasons"]))
        update("packing_dataset", accepted_cases=completed, geometry_counts=support["independent_groups"])
        pack_dataset(cfg)
        if training_config:
            verify_validation_gate(config_path, gate_path, gate)
            if (plan["cfd_source_sha256"] != _cfd_source_hashes()
                    or config_sha256(config_path) != config_hash
                    or gate["reference_sha256"] != _validation_reference_hashes()):
                raise RuntimeError("CFD inputs changed while CFD was running; use a new work root and revalidate")
            if (plan["training_source_sha256"] != _training_source_hashes()
                    or hashlib.sha256(Path(training_config).read_bytes()).hexdigest() != training_hash):
                raise RuntimeError("Training source/configuration changed while CFD was running")
            from ab_upt.training import load_config as load_training_config
            training = load_training_config(training_config)
            if Path(training["dataset_dir"]).resolve() != paths["dataset"].resolve():
                raise RuntimeError("Training config points at a different dataset")
            execution_path = paths["root"] / "training_execution.json"
            command = [sys.executable, "scripts/train_model.py", "--config", training_config]
            checkpoint = Path(training["output_dir"]) / "last.pt"
            if checkpoint.exists():
                command.extend(["--resume", str(checkpoint)])
            if stop_requested() or time.time() >= deadline:
                update("training_pending", stop_reason="stop_requested_or_budget_expired")
                return status
            # The device comes from the training config; train_model.py fails if it is unavailable.
            execution = {"stage": "training", "command": command, "last_launch_epoch": time.time(),
                         "device": training.get("training", {}).get("device", "cuda"),
                         "configuration_sha256": config_hash, "training_configuration_sha256": training_hash,
                         "training_source_sha256": training_sources,
                         "resume_checkpoint": str(checkpoint) if checkpoint.exists() else None}
            atomic_json(execution_path, execution)
            update("training")
            with (paths["logs"] / "training.log").open("a") as log:
                process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                           start_new_session=True)
                execution.update(child_pid=process.pid)
                atomic_json(execution_path, execution)
                try:
                    while process.poll() is None:
                        if stop_requested() or time.time() >= deadline:
                            terminate_session(process.pid)
                            process.wait()
                            execution.update(stage="training_pending", stop_reason="stop_requested_or_budget_expired",
                                             last_returncode=process.returncode, last_end_epoch=time.time())
                            atomic_json(execution_path, execution)
                            update("training_pending", stop_reason="stop_requested_or_budget_expired")
                            return status
                        time.sleep(10)
                    execution.update(stage="failed" if process.returncode else "complete",
                                     last_returncode=process.returncode, last_end_epoch=time.time())
                    atomic_json(execution_path, execution)
                    if process.returncode:
                        raise RuntimeError(f"Training exited with {process.returncode}; see logs/training.log")
                finally:
                    if process.poll() is None:
                        terminate_session(process.pid)
            update("complete", training_output=training["output_dir"])
        else:
            update("dataset_ready")
        return status
    except Exception as error:
        update("needs_attention", error=repr(error))
        raise
    finally:
        lock_stream.close()
        for sig, handler in previous_handlers.items():
            signal.signal(sig, handler)
