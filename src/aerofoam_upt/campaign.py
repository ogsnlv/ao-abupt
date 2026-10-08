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
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from copy import deepcopy
from datetime import datetime, timezone
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .case import render_case
from .config import config_sha256, ensure_project_dirs, load_config, read_config
from .dataset import pack_dataset
from .doe import generate_manifest
from .extract import extract_case
from .mesh import build_meshes
from .physics import FLOW_CONVENTION, solver_family_metadata
from .prepare import prepare_airfoils
from .runner import (DEFAULT_CASE_TIMEOUT_SECONDS, _owned_sessions, _run_one, case_lock_live,
                     record_result, save_manifest, terminate_session)


def atomic_json(path: Path, data: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def coverage_binning(cfg: dict) -> dict:
    """Predeclare joint condition bins from configured bounds, never outcomes."""
    axes = {}
    for name, count, scale, unit in (("reynolds", 4, "log", "dimensionless"),
                                     ("alpha_deg", 7, "linear", "degrees"),
                                     ("turbulence_intensity", 3, "log", "fraction")):
        bounds = np.asarray(cfg["sampling"][name], dtype=float)
        if (bounds.shape != (2,) or not np.isfinite(bounds).all() or bounds[0] >= bounds[1]
                or (scale == "log" and bounds[0] <= 0)):
            raise ValueError(f"Invalid configured coverage bounds: sampling.{name}")
        edges = np.geomspace(*bounds, count + 1) if scale == "log" else np.linspace(*bounds, count + 1)
        edges[0], edges[-1] = bounds
        axes[name] = {"edges": edges.tolist(), "scale": scale, "unit": unit, "bins": count}
    return {"method": "fixed configured bounds before outcomes", "axes": axes,
            "bin_order": list(axes), "interval_convention": "[lower, upper), final interval includes upper"}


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


def campaign_coverage(frame: pd.DataFrame, binning: dict, gate: dict) -> dict:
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


def _source_files() -> list[Path]:
    project = Path(__file__).resolve().parents[2]
    files = []
    for directory in ("src", "ab_upt", "scripts", "config", "tests"):
        files.extend(path for path in (project / directory).rglob("*")
                     if path.is_file() and (path.suffix in {".py", ".sh", ".yaml", ".json"}
                                            or path.name in {"LICENSE", "Notice"}
                                            or path.is_relative_to(project / "tests/fixtures")))
    files.extend(project / name for name in ("pyproject.toml", "requirements.lock.txt", "README.md", "LICENSE", "NOTICE",
                                           "workflow.sh", "run_naca4412.sh"))
    return files


def _source_hashes() -> dict:
    project = Path(__file__).resolve().parents[2]
    return {str(path.relative_to(project)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(_source_files())}


def _snapshot_sources(root: Path) -> dict:
    project = Path(__file__).resolve().parents[2]
    files = _source_files()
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
    case_cfg = deepcopy(cfg)
    case_cfg["solver"]["case_timeout_seconds"] = max(1, min(
        float(cfg["solver"].get("case_timeout_seconds", DEFAULT_CASE_TIMEOUT_SECONDS)), deadline - time.time()
    ))
    if not case.exists():
        render_case(row, case, paths["meshes"] / str(row["airfoil_id"]), cfg)
    else:
        metadata = json.loads((case / "case.json").read_text())
        required = {"case_id": str(row["case_id"]), "airfoil_id": str(row["airfoil_id"]),
                    "flow_convention": FLOW_CONVENTION,
                    "turbulence_model": cfg["solver"]["turbulence_model"],
                    **solver_family_metadata(cfg["solver"]["family"])}
        if any(metadata.get(key) != value for key, value in required.items()):
            raise RuntimeError(f"Existing case identity/fidelity mismatch: {case}")
        lock = case / ".running"
        if lock.exists():
            if case_lock_live(lock):
                raise RuntimeError(f"Case remains owned by a live process group: {case}")
            lock.unlink()
    # _run_one reuses a passed run and archives any interrupted or failed attempt.
    result = _run_one(str(case), case_cfg, force=False)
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
            digest = hashlib.sha256(target.read_bytes()).hexdigest()
            result["extraction"] = report
            result["result_path"] = str(target.resolve())
            result["result_sha256"] = digest
            result["prune_raw"] = not retain_raw
        except Exception as error:
            result["extraction_error"] = repr(error)
    return result


def _gpu_busy(timeout_seconds: float = 5.0) -> bool:
    query = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
        text=True, capture_output=True, check=True, timeout=timeout_seconds,
    )
    return bool(query.stdout.strip())


def _training_device(training: dict, options: dict, deadline: float, stopped,
                     update, receipt_path: Path, identity: dict) -> dict:
    """Choose a device without touching another process; preserve queue time on resume."""
    requested = training.get("training", {}).get("device", "cuda")
    if requested not in {"cpu", "cuda"}:
        raise ValueError("Campaign training device must be cpu or cuda")
    wait_seconds = options.get("gpu_wait_timeout_seconds")
    if wait_seconds is not None:
        wait_seconds = float(wait_seconds)
        if not math.isfinite(wait_seconds) or wait_seconds < 0:
            raise ValueError("gpu_wait_timeout_seconds must be finite and nonnegative")
    fallback = options.get("cpu_fallback", False)
    if not isinstance(fallback, bool) or (fallback and wait_seconds is None):
        raise ValueError("cpu_fallback must be boolean and requires gpu_wait_timeout_seconds")
    threads = options.get("cpu_threads", 4)
    if isinstance(threads, bool) or not isinstance(threads, int) or threads < 1:
        raise ValueError("cpu_threads must be a positive integer")
    if not math.isfinite(deadline):
        raise ValueError("Training deadline must be finite")
    identity = dict(identity, requested_device=requested)
    if receipt_path.exists():
        state = json.loads(receipt_path.read_text())
        if state["identity"] != identity:
            raise RuntimeError("Training execution provenance changed")
        started = float(state["gpu_wait_started_epoch"])
        if not math.isfinite(started) or not math.isfinite(float(state["deadline_epoch"])):
            raise ValueError("Saved training queue timestamps must be finite")
        deadline = min(deadline, state["deadline_epoch"])
    else:
        started = time.time()
        state = {"identity": identity, "requested_device": requested, "actual_device": None,
                 "fallback_reason": None, "gpu_wait_started_epoch": started}
    wait_deadline = min(deadline, started + wait_seconds) if wait_seconds is not None else deadline
    state.update(deadline_epoch=deadline, gpu_wait_deadline_epoch=wait_deadline,
                 gpu_wait_timeout_seconds=wait_seconds, cpu_fallback_enabled=fallback)

    def save(stage, **extra):
        if stage != "training_pending":
            state.pop("stop_reason", None)
        state.update(stage=stage, updated_utc=datetime.now(timezone.utc).isoformat(), **extra)
        atomic_json(receipt_path, state)
        update(stage, requested_device=requested, actual_device=state.get("actual_device"),
               fallback_reason=state.get("fallback_reason"), cpu_threads=state.get("cpu_threads"),
               training_execution=str(receipt_path),
               **({"stop_reason": state["stop_reason"]} if stage == "training_pending" else {}))

    def select(device, reason=None):
        save("training_device_selected", actual_device=device, fallback_reason=reason,
             cpu_threads=threads if device == "cpu" else None,
             actual_precision="float32" if device == "cpu" else training.get("training", {}).get("precision", "bfloat16"),
             gpu_wait_elapsed_seconds=max(0., time.time() - started))
        return state

    while True:
        if stopped() or time.time() >= deadline:
            save("training_pending", stop_reason="stop_requested_or_budget_expired")
            return state
        if requested == "cpu":
            return select("cpu")
        if state.get("actual_device") == "cpu":
            return select("cpu", state["fallback_reason"])
        if time.time() >= wait_deadline:
            if fallback:
                return select("cpu", "gpu_wait_timeout")
            save("training_pending", stop_reason="gpu_wait_timeout")
            return state
        remaining = min(deadline, wait_deadline) - time.time()
        if remaining <= 0:
            continue
        # Persist the first queue start before a potentially interrupted query.
        save("waiting_for_gpu", gpu_wait_elapsed_seconds=max(0., time.time() - started))
        try:
            busy = _gpu_busy(timeout_seconds=min(5.0, remaining))
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError, OSError) as error:
            state["gpu_query_error"] = repr(error)
            save("waiting_for_gpu", gpu_wait_elapsed_seconds=max(0., time.time() - started))
            if not fallback:
                raise
            busy = True  # An unknown GPU state never authorizes a CUDA launch.
        if stopped() or time.time() >= deadline:
            save("training_pending", stop_reason="stop_requested_or_budget_expired")
            return state
        if not busy:
            return select("cuda")
        next_poll = min(time.time() + 30, deadline, wait_deadline)
        while not stopped() and time.time() < next_poll:
            time.sleep(max(0., min(1., next_poll - time.time())))


def run_campaign(config_path: str, training_config: str | None = None,
                 deadline_epoch: float | None = None) -> dict:
    cfg = load_config(config_path)
    paths = ensure_project_dirs(cfg)
    options = cfg.get("campaign", {})
    status_path = paths["root"] / "campaign_status.json"
    plan_path = paths["root"] / "campaign_plan.json"
    lock_path = paths["root"] / ".campaign.lock"
    status = {"stage": "initializing", "pid": os.getpid()}
    stop_requested = False

    def update(stage: str, **extra):
        status.update(stage=stage, updated_utc=datetime.now(timezone.utc).isoformat(), **extra)
        atomic_json(status_path, status)
        print(json.dumps(status, allow_nan=False), flush=True)

    def stop(signum, _frame):
        nonlocal stop_requested
        stop_requested = True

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
    previous_handlers = {sig: signal.signal(sig, stop) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        if os.environ.get("WM_PROJECT_VERSION") != "v2512":
            raise RuntimeError("Source scripts/environment.sh for the pinned OpenCFD toolchain")
        if deadline_epoch is not None and not math.isfinite(deadline_epoch):
            raise ValueError("Campaign deadline must be finite")
        gate_path = Path(options["validation_gate"])
        gate = json.loads(gate_path.read_text())
        if gate.get("pilot_accepted") is not True:
            raise RuntimeError("Pilot validation has not passed; refusing a large CFD campaign")
        config_hash = config_sha256(config_path)
        if gate.get("base_config_sha256") != config_hash:
            raise RuntimeError("Validation gate does not match the campaign configuration")
        if gate.get("source_sha256") != _source_hashes():
            raise RuntimeError("Source changed since pilot validation; revalidate before launching CFD")
        training_hash = hashlib.sha256(Path(training_config).read_bytes()).hexdigest() if training_config else None
        binning = coverage_binning(cfg)
        if plan_path.exists():
            plan = json.loads(plan_path.read_text())
            if plan["configuration_sha256"] != config_hash:
                raise RuntimeError("Campaign config changed; use a new work root")
            if plan["source_sha256"] != _source_hashes() or plan.get("training_sha256") != training_hash:
                raise RuntimeError("Source or training configuration changed since campaign snapshot")
            if plan.get("coverage_binning") != binning:
                raise RuntimeError("Predeclared campaign coverage bins changed; use a new work root")
        else:
            started = time.time()
            plan = {
                "started_epoch": started,
                "deadline_epoch": min(started + 3600 * float(options.get("maximum_wall_hours", 168)),
                                      deadline_epoch if deadline_epoch is not None else float("inf")),
                "configuration_sha256": config_hash,
                "validation_gate": gate,
                "source_sha256": _snapshot_sources(paths["root"]),
                "openfoam_version": os.environ.get("WM_PROJECT_VERSION"),
                "training_config": training_config,
                "training_sha256": training_hash,
                "coverage_binning": binning,
            }
            atomic_json(plan_path, plan)
            (paths["root"] / "workflow_config.yaml").write_text(yaml.safe_dump(read_config(config_path), sort_keys=False))
        deadline = plan["deadline_epoch"]
        if deadline_epoch is not None:
            deadline = min(deadline, deadline_epoch)
        if not math.isfinite(deadline):
            raise ValueError("Campaign deadline must be finite")
        reserve_hours = float(options.get("training_reserve_hours", 0)) if training_config else 0.0
        if not 0 <= reserve_hours < float(options.get("maximum_wall_hours", 168)):
            raise ValueError("training_reserve_hours must be nonnegative and less than maximum_wall_hours")
        cfd_deadline = deadline - 3600 * reserve_hours
        update("preparing_geometry", deadline_utc=datetime.fromtimestamp(deadline, timezone.utc).isoformat(),
               cfd_deadline_utc=datetime.fromtimestamp(cfd_deadline, timezone.utc).isoformat())
        prepare_airfoils(cfg)
        manifest_path = generate_manifest(cfg)
        frame = pd.read_csv(manifest_path, dtype={"case_id": str, "airfoil_id": str})
        for column in ("case_dir", "result_path", "result_sha256", "extraction_error", "mesh_error", "qc_reasons"):
            frame[column] = frame[column].astype(object) if column in frame else pd.Series(None, index=frame.index, dtype=object)
        atomic_json(paths["dataset"] / "coverage.json", campaign_coverage(frame, binning, gate))
        update("building_meshes", total_cases=len(frame), total_geometries=int(frame.airfoil_id.nunique()))
        for airfoil_id in sorted(frame.airfoil_id.unique()):
            pending = (frame.airfoil_id == airfoil_id) & frame.status.isin(["planned", "case_created", "running", "complete"])
            if not pending.any():
                continue
            if stop_requested or time.time() >= cfd_deadline:
                break
            try:
                build_meshes(cfg, execute=True, airfoil_ids={airfoil_id},
                             timeout_seconds=max(1, min(float(cfg["mesh"].get("timeout_seconds", 300)), cfd_deadline - time.time())))
            except Exception as error:
                frame.loc[pending, "status"] = "mesh_failed"
                frame.loc[pending, "mesh_error"] = repr(error)
                save_manifest(frame, manifest_path)
                update("building_meshes", last_mesh_failure={"airfoil_id": airfoil_id, "error": repr(error)})
        atomic_json(paths["dataset"] / "coverage.json", campaign_coverage(frame, binning, gate))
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
        completed = int((frame.status == "extracted").sum())
        failures = int(frame.status.isin(["failed", "extraction_failed"]).sum())
        consecutive_failures = 0
        retained = set(options.get("retain_raw_case_ids", []))
        minimum_disk = float(options.get("minimum_free_disk_gb", 35)) * 1024**3
        update("running_cfd", accepted_cases=completed, failed_cases=failures)
        with ThreadPoolExecutor(max_workers=jobs) as executor:
            while in_flight or not exhausted:
                while len(in_flight) < jobs and not exhausted and not stop_requested:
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
                    in_flight[executor.submit(_case_job, row, cfg, cfd_deadline, retain)] = index
                if stop_requested:
                    exhausted = True
                    for session in _owned_sessions():  # running Allrun sessions
                        terminate_session(session, grace_seconds=2)
                if not in_flight:
                    break
                done, _ = wait(in_flight, timeout=30, return_when=FIRST_COMPLETED)
                for future in done:
                    index = in_flight.pop(future)
                    result = {}
                    try:
                        result = future.result()
                        if stop_requested and "extraction" not in result:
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
                    except Exception as error:
                        frame.loc[index, "status"] = "failed"
                        frame.loc[index, "extraction_error"] = repr(error)
                        failures += 1
                        consecutive_failures += 1
                    save_manifest(frame, manifest_path)
                    # Commit the sample path/hash/status before discarding any
                    # raw outputs: a crash always leaves a recoverable state.
                    if frame.loc[index, "status"] == "extracted" and result.get("prune_raw"):
                        _prune_transient_outputs(Path(frame.loc[index, "case_dir"]))
                    update("running_cfd", accepted_cases=completed, failed_cases=failures,
                           active_cases=len(in_flight), last_case=str(frame.loc[index, "case_id"]),
                           counts=frame.status.value_counts().to_dict())
                    if consecutive_failures >= int(options.get("stop_after_consecutive_failures", 6)) or (
                        completed + failures >= 30 and failures / (completed + failures) > float(options.get("maximum_fail_fraction", .3))
                    ):
                        exhausted = True
                        status["stop_reason"] = "excessive_case_failures"
        atomic_json(paths["dataset"] / "coverage.json", campaign_coverage(frame, binning, gate))
        if stop_requested:
            update("stopped", stop_reason="requested_process_stop")
            return status
        good = frame[frame.status == "extracted"]
        if len(good) < int(options.get("minimum_samples_for_training", 100)):
            raise RuntimeError(f"Only {len(good)} accepted samples; insufficient for configured training gate")
        geometry_counts = good.groupby("split").geometry_group.nunique().to_dict()
        minimum_geometries = int(options.get("minimum_geometries_per_split", 3))
        if any(geometry_counts.get(split, 0) < minimum_geometries for split in ("train", "validation", "test")):
            raise RuntimeError(f"Too few independent geometries per split: {geometry_counts}")
        update("packing_dataset", accepted_cases=len(good), geometry_counts=geometry_counts)
        pack_dataset(cfg)
        attempted_count = int(frame.status.isin(["extracted", "failed", "extraction_failed"]).sum())
        failed_count = int(frame.status.isin(["failed", "extraction_failed"]).sum())
        if status.get("stop_reason") == "excessive_case_failures" or (
            attempted_count >= 30 and failed_count / attempted_count > float(options.get("maximum_fail_fraction", .3))
        ):
            raise RuntimeError("Campaign failed its acceptance-rate gate; dataset saved for diagnosis, training withheld")
        if training_config:
            if plan["source_sha256"] != _source_hashes() or hashlib.sha256(Path(training_config).read_bytes()).hexdigest() != training_hash:
                raise RuntimeError("Source/training configuration changed while CFD was running")
            from ab_upt.training import load_config as load_training_config
            training = load_training_config(training_config)
            if Path(training["dataset_dir"]).resolve() != paths["dataset"].resolve():
                raise RuntimeError("Training config points at a different dataset")
            execution_path = paths["root"] / "training_execution.json"
            execution = _training_device(training, options, deadline, lambda: stop_requested, update,
                                         execution_path, {"configuration_sha256": config_hash,
                                                          "training_sha256": training_hash,
                                                          "source_sha256": plan["source_sha256"]})
            if execution["stage"] == "training_pending":
                return status
            command = [sys.executable, "scripts/train_model.py", "--config", training_config]
            environment = os.environ.copy()
            if execution["actual_device"] == "cpu":
                command.extend(["--device", "cpu"])
                environment.update(OMP_NUM_THREADS=str(execution["cpu_threads"]),
                                   MKL_NUM_THREADS=str(execution["cpu_threads"]),
                                   OPENBLAS_NUM_THREADS=str(execution["cpu_threads"]), CUDA_VISIBLE_DEVICES="")
            checkpoint = Path(training["output_dir"]) / "last.pt"
            if checkpoint.exists():
                command.extend(["--resume", str(checkpoint)])
            if stop_requested or time.time() >= deadline:
                update("training_pending", stop_reason="stop_requested_or_budget_expired")
                return status
            execution.update(stage="training", command=command, last_launch_epoch=time.time(),
                             resume_checkpoint=str(checkpoint) if checkpoint.exists() else None)
            atomic_json(execution_path, execution)
            update("training")
            with (paths["logs"] / "training.log").open("a") as log:
                process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                           start_new_session=True, env=environment)
                execution.update(child_pid=process.pid)
                atomic_json(execution_path, execution)
                try:
                    while process.poll() is None:
                        if stop_requested or time.time() >= deadline:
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
        lock_path.unlink(missing_ok=True)
        lock_stream.close()
        for sig, handler in previous_handlers.items():
            signal.signal(sig, handler)
