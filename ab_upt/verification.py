"""Independent fixed-Re CFD polars and target-lift verification, isolated from training roots."""
from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import shutil
import signal
import tempfile
from collections.abc import Callable
from copy import deepcopy
from dataclasses import asdict
from itertools import pairwise
from pathlib import Path

import numpy as np
import yaml

from ao_abupt.airfoil import PreparedAirfoil, write_prepared_airfoil
from ao_abupt.campaign import _case_job, _cfd_source_hashes, atomic_json
from ao_abupt.config import config_sha256, ensure_project_dirs, load_config, project_paths
from ao_abupt.cst import CSTParameters, coordinates_from_cst
from ao_abupt.dataset import read_index, verify_file
from ao_abupt.doe import _case_id, generate_manifest
from ao_abupt.geometry_catalog import geometry_digest, seeded_key, sha256_file
from ao_abupt.mesh import build_meshes
from ao_abupt.physics import solver_family_metadata, state_from_re_ma
from ao_abupt.prepare import prepare_airfoils
from ao_abupt.runner import _owned_sessions, terminate_session
from ao_abupt.validation import (
    CELL_KEYS,
    MESH_TOLERANCES,
    _validation_settings,
    verify_validation_gate,
)

from .design_space import check_geometry
from .mission import Mission, OperatingPoint

# All methods receive the same scan, root-refinement limit and CFD acceptance policy.
REFINEMENT = 1.4
SCAN_POINTS = 8
MAX_REFINEMENTS = 6


def verify_polar(point: OperatingPoint, mission: Mission, solve: Callable[[float], dict]) -> dict:
    """Start from a fixed sweep, independent of any model's predicted incidence."""
    samples = []

    def measure(alpha: float) -> dict:
        row = {**solve(float(alpha)), "alpha_deg": float(alpha)}
        if row["status"] == "accepted" and not all(math.isfinite(row[k]) for k in ("cl", "cd", "cm")):
            raise ValueError("Nonfinite coefficients in accepted polar sample")
        samples.append(row)
        return row

    def finish(reason: str, root: dict | None = None) -> dict:
        return {**asdict(point), "status": reason, "feasible": reason == "verified",
                "solution": root, "samples": samples}

    scan = [measure(alpha) for alpha in np.linspace(*mission.alpha_deg, SCAN_POINTS)]
    if any(row["status"] != "accepted" for row in scan):
        return finish("incomplete_sweep")
    target = point.target_cl
    for left, right in pairwise(scan):
        slope = (right["cl"] - left["cl"]) / (right["alpha_deg"] - left["alpha_deg"])
        if (left["cl"] <= target + mission.lift_tolerance and target - mission.lift_tolerance <= right["cl"]
                and slope >= mission.min_lift_slope_per_degree):
            break
    else:
        return finish("no_increasing_bracket")
    root = min((left, right), key=lambda row: abs(row["cl"] - target))
    for iteration in range(MAX_REFINEMENTS):
        if abs(root["cl"] - target) <= mission.lift_tolerance:
            break
        fraction = (target - left["cl"]) / (right["cl"] - left["cl"])
        if iteration % 3 == 2:
            fraction = .5
        root = measure(left["alpha_deg"] + fraction * (right["alpha_deg"] - left["alpha_deg"]))
        if root["status"] != "accepted":
            return finish("refinement_failed")
        if root["cl"] < target:
            left = root
        else:
            right = root
    if abs(root["cl"] - target) > mission.lift_tolerance:
        return finish("lift_tolerance_unmet", root)
    # A steep coarse bracket can hide a flat branch at the refined crossing.
    width = right["alpha_deg"] - left["alpha_deg"]
    if width <= 0 or (right["cl"] - left["cl"]) / width < mission.min_lift_slope_per_degree:
        return finish("insufficient_lift_slope", root)
    if abs(root["cm"]) > mission.max_abs_cm or root["cd"] <= 0:
        return finish("aerodynamic_constraints_failed", root)
    return finish("verified", root)


def _grid_config(base: dict, root: Path, enlarged: bool) -> dict:
    cfg = deepcopy(base)
    cfg["project"]["root"] = str(root)
    cfg["postprocess"]["store_raw_openfoam_case"] = True
    caps = _validation_settings(base)
    cfg["solver"]["case_timeout_seconds"] = caps["refined_case_timeout_seconds"]
    cfg["solver"]["max_iterations"] = caps["max_iterations"]
    for key in CELL_KEYS:
        cfg["mesh"][key] = round(REFINEMENT * base["mesh"][key])
    if enlarged:
        extension = _validation_settings(cfg)["domain_enlargement"]
        cfg["mesh"].update(extension["enlarged_domain_chords"],
                           radial_cells=extension["radial"]["enlarged_cells"],
                           wake_cells=extension["wake"]["enlarged_cells"],
                           wake_grading=extension["wake"]["enlarged_overall_grading"])
    return cfg


def _shape(vector, points_per_side: int) -> PreparedAirfoil:
    p = np.asarray(vector, dtype=float)
    if p.shape != (18,) or not np.isfinite(p).all() or p[-1] != 0.:
        raise ValueError("Verification requires a finite, sharp-TE CST design")
    cst = CSTParameters(p[:8], p[8:16], p[-2], p[-1])
    xy = coordinates_from_cst(cst, points_per_side)
    upper, lower = xy[:points_per_side][::-1], xy[points_per_side - 1:]
    thickness = upper[:, 1] - lower[:, 1]
    digest = geometry_digest(xy)
    name = f"audit-{digest[:16]}"
    return PreparedAirfoil(name=name, airfoil_id=name, contour=xy, cst=cst, cst_fit_rmse=0.,
                           max_thickness=float(thickness.max()), max_thickness_x=float(upper[thickness.argmax(), 0]),
                           max_camber=float(np.abs((upper[:, 1] + lower[:, 1]) / 2).max()),
                           min_surface_gap=float(thickness[1:-1].min()), source="exact_cst_verification",
                           normalized_source_sha256=digest)


def _persist_shape(cfg: dict, shape: PreparedAirfoil) -> None:
    directory = ensure_project_dirs(cfg)["airfoils"] / shape.airfoil_id
    metadata = dict(shape.metadata(), geometry_sha256=geometry_digest(shape.contour))
    if directory.exists():
        with np.load(directory / "geometry.npz", allow_pickle=False) as stored:
            if (not np.array_equal(shape.contour, stored["contour"])
                    or not np.array_equal(shape.cst.vector(), stored["cst_vector"])
                    or json.loads((directory / "metadata.json").read_text()) != metadata):
                raise ValueError("Verification geometry changed on disk")
    else:
        write_prepared_airfoil(directory, shape)
        atomic_json(directory / "metadata.json", metadata)


def _case_row(cfg: dict, shape: PreparedAirfoil, point: OperatingPoint, alpha: float) -> dict:
    sampling = cfg["sampling"]
    thermo = {k: v for k, v in sampling["thermodynamic_state"].items() if k != "pressure_Pa"}
    state = state_from_re_ma(
        reynolds=point.reynolds, mach=point.mach, alpha_deg=alpha,
        turbulence_intensity=point.turbulence_intensity,
        turbulent_length_scale_over_c=sampling["turbulent_length_scale_over_c"], **thermo).as_dict()
    row = {"case_id": _case_id(shape.airfoil_id, state), "airfoil_id": shape.airfoil_id,
           "airfoil_name": shape.name, "airfoil_dir": str(project_paths(cfg)["airfoils"] / shape.airfoil_id),
           "geometry_sha256": geometry_digest(shape.contour), "geometry_group": shape.airfoil_id,
           "split": "independent_verification", "status": "case_created"}
    for key, value in state.items():
        if isinstance(value, (tuple, list)):
            row.update({f"{key}_{i}": component for i, component in enumerate(value)})
        else:
            row[key] = value
    return row


def _measure(cfg: dict, shape: PreparedAirfoil, point: OperatingPoint, alpha: float,
             *, read_only: bool = False) -> dict:
    paths = project_paths(cfg)
    row = _case_row(cfg, shape, point, alpha)
    target = paths["results"] / f"{row['case_id']}.npz"
    receipt = target.with_suffix(".receipt.json")
    if receipt.is_file():
        result = json.loads(receipt.read_text())
    elif read_only:
        raise ValueError(f"Missing verification receipt for {row['case_id']}")
    else:
        if shutil.disk_usage(paths["root"]).free < cfg["campaign"]["minimum_free_disk_gb"] * 1024**3:
            raise RuntimeError("Disk reserve reached. Resume after making space.")
        job = _case_job(row, cfg, deadline=math.inf, retain_raw=True)
        result = {"case_id": row["case_id"], "status": "failed", "reasons": job["qc"].get("reasons", []),
                  "elapsed_seconds": job.get("elapsed_seconds"), "extraction_error": job.get("extraction_error")}
        if "extraction" in job:
            result.update(status="accepted", result_sha256=job["result_sha256"],
                          **job["extraction"]["reference_coefficients"])
        atomic_json(receipt, result)
    if result["case_id"] != row["case_id"] or result["status"] not in {"accepted", "failed"}:
        raise ValueError("Verification case ID or status differs from receipt")
    if result["status"] == "accepted":
        # Receipts supply the digest and coefficients only. Derive identity and inputs from the plan.
        expected = {**row, **{k: result[k] for k in ("cl", "cd", "cm", "result_sha256")}}
        verify_file(target, expected, {**solver_family_metadata(cfg["solver"]["family"]),
                                       "turbulence_model": cfg["solver"]["turbulence_model"]})
        with np.load(target, allow_pickle=False) as sample:
            coefficients = sample["coefficients"]
        for key, value in zip(("cl", "cd", "cm"), coefficients, strict=True):
            if coefficients.dtype.type(result[key]) != value:
                raise ValueError("Polar receipt disagrees with the stored coefficients")
            result[key] = float(value)
    return result


def held_out_shapes(base: dict, root: Path, count: int) -> list[dict]:
    """Use one unaugmented shape per test group, chosen without looking at labels."""
    cfg = deepcopy(base)
    cfg["project"]["root"] = str(root / "catalog")
    prepare_airfoils(cfg)
    frame = read_index(generate_manifest(cfg))
    shapes = []
    for row in frame.loc[frame.split == "test"].drop_duplicates("airfoil_id").itertuples():
        directory = Path(row.airfoil_dir)
        metadata = json.loads((directory / "metadata.json").read_text())
        if not metadata.get("parent_airfoil_id"):
            shapes.append({"name": row.airfoil_id, "group": row.geometry_group, "split": row.split,
                           "vector": metadata["cst_vector"], "geometry_sha256": row.geometry_sha256})
    selections = {}
    for shape in sorted(shapes, key=lambda s: seeded_key(cfg["project"]["random_seed"], s["name"])):
        selections.setdefault(shape["group"], shape)
    if not 1 <= count <= len(selections):
        raise ValueError(f"Choose between 1 and {len(selections)} held-out groups")
    return list(selections.values())[:count]


def _finalists(paths: list[Path], mission: Mission, settings: dict, base: dict) -> list[dict]:
    designs = []
    protocol = None
    if len({path.stem for path in paths}) != len(paths):
        raise ValueError("Use unique design filenames for unambiguous comparison labels")
    for path in paths:
        report = json.loads(path.read_text())
        run = (report["initial"]["cst_vector"], report["model"]["dataset_fingerprint"],
               report["steps"], report["learning_rate"])
        if protocol is not None and protocol != run:
            raise ValueError("Matched verification requires the same start, dataset and search settings")
        protocol = run
        if report["mission"] != settings:
            raise ValueError("Verification requires the same frozen mission as the optimizer")
        expected = {key: base["sampling"][key] for key in (
            "reynolds", "alpha_deg", "mach", "thermodynamic_state",
            "turbulence_intensity", "turbulent_length_scale_over_c")}
        if report["sampling"] != expected:
            raise ValueError("Verification campaign and model operating conditions differ")
        for label in ("initial", "best"):
            entry = report[label]
            check_geometry(entry["cst_vector"], mission.geometry)
            if len(entry["states"]) != len(mission.points):
                raise ValueError("Missing model predictions for verification")
            for row, point in zip(entry["states"], mission.points, strict=True):
                if not all(row[key] == value for key, value in asdict(point).items()):
                    raise ValueError("Model prediction and frozen mission differ")
                if not (mission.alpha_deg[0] <= row["alpha_deg"] <= mission.alpha_deg[1]
                        and abs(row["cl"] - point.target_cl) <= mission.lift_tolerance
                        and row["dcl_per_degree"] >= mission.min_lift_slope_per_degree
                        and 0 < row["cd"] < math.inf and abs(row["cm"]) <= mission.max_abs_cm):
                    raise ValueError("Infeasible model prediction in design file")
            if not math.isclose(_energy(mission, entry["states"]), entry["energy_j_per_m"], rel_tol=1e-12):
                raise ValueError("Saved design energy disagrees with the predicted states")
            designs.append({"name": f"{path.stem}-{label}", "result_sha256": sha256_file(path),
                            "vector": entry["cst_vector"], "prediction": entry,
                            "method": report["model"]["kind"], "role": label})
    return designs


def _energy(mission: Mission, states: list[dict]) -> float:
    return sum(max(row["energy_weight"] * row["cd"] for row in states
                   if row["phase"] == phase and (mission.objective == "robust"
                   or row["turbulence_intensity"] == mission.nominal_tu))
               for phase in dict.fromkeys(p.phase for p in mission.points))


def _assess(design: dict, mission: Mission, polar_by_grid: dict[str, list[dict]]) -> dict:
    base = polar_by_grid["refined"]
    enlarged = polar_by_grid["enlarged"]
    report = {"name": design["name"], "grid_results": polar_by_grid, "verified": False,
              "verified_states": sum(row["feasible"] for row in base), "total_states": len(base)}
    if not base or len(base) != len(enlarged) or not all(row["feasible"] for row in base + enlarged):
        report["reason"] = "unresolved_or_infeasible_state"
        return report
    deltas = []
    for left, right in zip(base, enlarged, strict=True):
        deltas.append({key: abs(left["solution"][key] - right["solution"][key]) for key in MESH_TOLERANCES})
    report["domain_absolute_differences"] = deltas
    if any(not row[key] <= limit for row in deltas for key, limit in MESH_TOLERANCES.items()):
        report["reason"] = "domain_sensitivity"
        return report
    report["verified"] = True
    if "prediction" in design:
        energy = _energy(mission, [dict(row, cd=row["solution"]["cd"]) for row in base])
        prediction = design["prediction"]
        report.update(energy_j_per_m=energy, predicted_energy_j_per_m=prediction["energy_j_per_m"],
                      energy_error_j_per_m=prediction["energy_j_per_m"] - energy,
                      errors_at_target_lift=[
                          {key: pred[key] - cfd["solution"][key] for key in ("cd", "alpha_deg", "cm")}
                          for pred, cfd in zip(prediction["states"], base, strict=True)])
    return report


def _paired_improvements(designs: list[dict], results: list[dict]) -> list[dict]:
    """Credit a reduction in CFD energy only if both matched designs passed every check."""
    comparisons = []
    for index in range(0, len(results), 2):
        start, final = results[index:index + 2]
        design = designs[index + 1]
        passed = start["verified"] and final["verified"]
        entry = {"method": design["method"], "initial": start["name"], "best": final["name"],
                 "verified": passed, "reduction_j_per_m": None, "reduction_percent": None}
        if passed:
            delta = start["energy_j_per_m"] - final["energy_j_per_m"]
            entry.update(reduction_j_per_m=delta, reduction_percent=100 * delta / start["energy_j_per_m"])
        comparisons.append(entry)
    return comparisons


def _protocol(config_path: Path, base: dict, settings: dict, held_out_groups: int | None):
    mission = Mission.from_config(settings, base["sampling"], base["airfoils"])
    points = [p for p in mission.points if held_out_groups is None or p.turbulence_intensity == mission.nominal_tu]
    identity = {"configuration_sha256": config_sha256(config_path), "mission": settings,
                "cfd_source": _cfd_source_hashes(),
                "verification_source": {p: sha256_file(Path(__file__).with_name(p)) for p in
                                        ("verification.py", "mission.py", "design_space.py")},
                "held_out_groups": held_out_groups, "refinement": REFINEMENT,
                "scan_alpha_deg": np.linspace(*mission.alpha_deg, SCAN_POINTS).tolist(),
                "max_refinements": MAX_REFINEMENTS, "domain_limits": MESH_TOLERANCES,
                "max_cases_per_shape": 2 * len(points) * (SCAN_POINTS + MAX_REFINEMENTS),
                "points": [asdict(p) for p in points], "training_eligible": False}
    return mission, points, identity


def _tasks(base: dict, root: Path, shapes: list[dict]):
    for i, design in enumerate(shapes):
        shape = _shape(design["vector"], base["airfoils"]["points_per_side"])
        if "geometry_sha256" in design and geometry_digest(shape.contour) != design["geometry_sha256"]:
            raise ValueError("The held-out shape changed before verification")
        grids = {grid: _grid_config(base, root / f"shape-{i:03d}" / grid, grid == "enlarged")
                 for grid in ("refined", "enlarged")}
        yield design, shape, grids


def _run_polars(config_path: Path, base: dict, root: Path, mission: Mission, points: list[OperatingPoint],
                tasks, *, read_only: bool) -> dict:
    gate = Path(base["campaign"]["validation_gate"])
    verify_validation_gate(config_path, gate, json.loads(gate.read_text()))
    result_path = root / "verification_report.json"
    report = {"status": "running", "training_eligible": False, "shapes": [],
              "verification_plan_sha256": sha256_file(root / "verification_plan.json"),
              "gate_sha256": sha256_file(gate)}
    if not read_only:
        atomic_json(result_path, report)
    designs = []
    for design, shape, grids in tasks:
        designs.append(design)
        polar_by_grid = {}
        for grid, cfg in grids.items():
            polar_by_grid[grid] = []
            for point in points:
                def solve(alpha, cfg=cfg, shape=shape, point=point):
                    return _measure(cfg, shape, point, alpha, read_only=read_only)

                polar_by_grid[grid].append(verify_polar(point, mission, solve))
        report["shapes"].append(_assess(design, mission, polar_by_grid))
        if not read_only:
            atomic_json(result_path, report)
    if not report["shapes"]:
        raise ValueError("No verification shapes")
    if "prediction" in designs[0]:
        report["paired_improvements"] = _paired_improvements(designs, report["shapes"])
    report["status"] = "verified" if all(row["verified"] for row in report["shapes"]) else "failed"
    if read_only:
        if report != json.loads(result_path.read_text()):
            raise ValueError("Polar report differs from the verified CFD samples")
    else:
        atomic_json(result_path, report)
    return report


def read_verified_polars(root: Path, config_path: Path) -> tuple[dict, dict]:
    """Rebuild the held-out group selection and replay the sweep using receipts only."""
    root = root.resolve()
    with (root / ".verification.lock").open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        plan = json.loads((root / "verification_plan.json").read_text())
        count = plan["identity"]["held_out_groups"]
        if type(count) is not int or count < 1:
            raise ValueError("A held-out verification plan is required")
        base = load_config(config_path)
        mission, points, identity = _protocol(config_path, base, plan["identity"]["mission"], count)
        if identity != plan["identity"]:
            raise ValueError("Incompatible polar verification protocol")
        with tempfile.TemporaryDirectory() as directory:
            expected = held_out_shapes(base, Path(directory), count)
        if plan["shapes"] != expected:
            raise ValueError("Held-out verification set differs from the frozen group selection")
        report = _run_polars(config_path, base, root, mission, points, _tasks(base, root, expected), read_only=True)
        return plan, report


def verify(config_path: Path, mission_path: Path, root: Path, *, designs: list[Path] | None = None,
           held_out_groups: int | None = None, screen: bool = False, execute: bool = False) -> dict:
    """Write the complete protocol first. Only an explicit execution can start fresh CFD."""
    if bool(designs) == (held_out_groups is not None):
        raise ValueError("Select either optimizer design files or a held-out group count")
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".verification.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan_path = root / "verification_plan.json"
        if not plan_path.is_file() and any(p.name != ".verification.lock" for p in root.iterdir()):
            raise ValueError("Use a fresh verification root")
        base = load_config(config_path)
        settings = yaml.safe_load(mission_path.read_text())
        mission, points, identity = _protocol(config_path, base, settings, held_out_groups)
        prior = json.loads(plan_path.read_text()) if plan_path.exists() else None
        if prior and prior["identity"] != identity:
            raise ValueError("Verification protocol changed. Use a fresh root.")
        shapes = (_finalists(designs, mission, settings, base) if designs
                  else held_out_shapes(base, root, held_out_groups))
        plan = {"identity": identity, "shapes": shapes}
        if prior is not None and plan != prior:
            raise ValueError("Verification designs changed. Use a fresh root.")
        if prior is None:
            atomic_json(plan_path, plan)
        tasks = list(_tasks(base, root, shapes))
        for _, shape, grids in tasks:
            for cfg in grids.values():
                _persist_shape(cfg, shape)
                build_meshes(cfg, execute=screen or execute, airfoil_ids={shape.airfoil_id}, timeout_seconds=900)
        if not execute:
            return {"status": "screened" if screen else "prepared", "shapes": len(tasks),
                    "max_cases_per_shape": identity["max_cases_per_shape"], "training_eligible": False}
        if os.environ.get("WM_PROJECT_VERSION") != "v2512":
            raise RuntimeError("Source scripts/environment.sh to run verification")
        return _run_polars(config_path, base, root, mission, points, tasks, read_only=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config/workflow.uav.yaml"))
    parser.add_argument("--mission", type=Path, default=Path("config/mission.uav.yaml"))
    parser.add_argument("--root", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--design", type=Path, action="append", help="Optimizer JSON including its matched start")
    mode.add_argument("--held-out-groups", type=int)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--screen", action="store_true", help="Build and check all grids without solving")
    action.add_argument("--execute", action="store_true", help="Run the frozen CFD verification protocol")
    args = parser.parse_args()

    def stop(_signal, _frame):
        raise KeyboardInterrupt

    prior_sessions = _owned_sessions()
    signal.signal(signal.SIGTERM, stop)
    try:
        report = verify(args.config, args.mission, args.root, designs=args.design,
                        held_out_groups=args.held_out_groups, screen=args.screen, execute=args.execute)
    finally:
        for session in _owned_sessions() - prior_sessions:
            terminate_session(session)
    print(json.dumps({"status": report["status"], "root": str(args.root)}))
    return 2 if report["status"] == "failed" else 0


if __name__ == "__main__":
    raise SystemExit(main())
