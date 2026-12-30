from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np

from .physics import solver_family_metadata
from .vtk_legacy import find_legacy_vtk_pair, legacy_vtk_time


def _restart_order(path: Path) -> tuple[float, str]:
    try:
        start = float(path.parent.name)
    except ValueError:
        start = -1.0
    return start, str(path)


def parse_force_coefficients(case_dir: str | Path) -> dict[str, np.ndarray]:
    """Merge active histories by simulation time; exclude archived attempts.

    Later restarts replace overlapping times. QC separately requires agreement
    with the canonical solver log and exported field time.
    """
    case_dir = Path(case_dir)
    candidates = sorted(case_dir.glob("postProcessing/forceCoeffs/**/coefficient*.dat"),
                        key=_restart_order)
    if not candidates:
        raise FileNotFoundError(f"No force coefficient data found in {case_dir}")
    records: dict[float, dict[str, float]] = {}
    sources: dict[float, Path] = {}
    names: list[str] | None = None
    for path in candidates:
        header: list[str] | None = None
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.startswith("#"):
                words = stripped.lstrip("# ").split()
                if words and words[0].lower() == "time":
                    header = words
                continue
            try:
                values = [float(value) for value in stripped.split()]
            except ValueError as exc:
                raise ValueError(f"Invalid force row in {path}: {stripped[:120]}") from exc
            if not np.all(np.isfinite(values)):
                raise ValueError(f"Non-finite force coefficient in {path}")
            if header is None or len(header) != len(values):
                if len(values) == 13:
                    # (f)/(r) mean front/rear, not friction/pressure contributions.
                    header = ["Time", "Cd", "Cd(f)", "Cd(r)", "Cl", "Cl(f)", "Cl(r)",
                              "CmPitch", "CmRoll", "CmYaw", "Cs", "Cs(f)", "Cs(r)"]
                elif len(values) == 7:
                    header = ["Time", "Cd", "Cs", "Cl", "CmRoll", "CmPitch", "CmYaw"]
                else:
                    raise ValueError(f"Unsupported force table with {len(values)} columns: {path}")
            if not {"Time", "Cd", "Cl", "CmPitch"}.issubset(header):
                raise ValueError(f"Missing force columns in {path}: {header}")
            if names is not None and set(names) != set(header):
                raise ValueError("Force table columns changed across restart histories")
            names = header
            row = dict(zip(header, values))
            records[row["Time"]] = row
            sources[row["Time"]] = path
    if not records or names is None:
        raise ValueError(f"Force coefficient files contain no numeric rows in {case_dir}")
    times = sorted(records)
    return {name: np.asarray([records[t][name] for t in times]) for name in names} | {
        "_path": np.array(str(sources[times[-1]]))
    }


def _yplus_record(case_dir: Path) -> tuple[dict[str, float], float, Path] | None:
    rows: dict[float, tuple[dict[str, float], float, Path]] = {}
    for path in sorted(case_dir.glob("postProcessing/yPlus/**/*.dat"), key=_restart_order):
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            words = line.strip().split()
            if not words or words[0].startswith("#"):
                continue
            if len(words) >= 5:
                if words[1] not in {"aerofoil", "airfoil"}:
                    continue
                selected = [words[0], *words[-3:]]
            elif len(words) == 4:
                selected = words
            else:
                raise ValueError(f"Invalid yPlus record: {path}")
            try:
                time, minimum, maximum, average = map(float, selected)
            except ValueError as exc:
                raise ValueError(f"Invalid yPlus record: {path}") from exc
            if not np.all(np.isfinite([time, minimum, maximum, average])):
                raise ValueError(f"Non-finite yPlus record: {path}")
            if minimum < 0 or not minimum <= average <= maximum:
                raise ValueError(f"Inconsistent yPlus bounds: {path}")
            stats = {"minimum": minimum, "maximum": maximum, "average": average}
            rows[time] = (stats, time, path)
    return rows[max(rows)] if rows else None


def parse_yplus(case_dir: str | Path) -> dict[str, float] | None:
    record = _yplus_record(Path(case_dir))
    return record[0] if record else None


def evaluate_case(case_dir: str | Path, cfg: dict[str, Any]) -> dict[str, Any]:
    case_dir = Path(case_dir)
    qc_cfg = cfg["solver"]["convergence"]
    report: dict[str, Any] = {"case_dir": str(case_dir.resolve()), "passed": False, "reasons": []}
    reasons = report["reasons"]
    final_time: float | None = None
    fidelity = solver_family_metadata(cfg["solver"]["family"])
    report.update(fidelity)
    metadata_path = case_dir / "case.json"
    if metadata_path.exists():
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            if any(metadata.get(key) != value for key, value in fidelity.items()):
                reasons.append("solver_family_or_units_mismatch")
        except (OSError, ValueError) as exc:
            reasons.append("invalid_case_metadata")
            report["metadata_error"] = str(exc)

    # An archived baseline/rejected attempt is never evidence for the active run.
    log_path = case_dir / f"log.{fidelity['solver_executable']}"
    if not log_path.exists():
        reasons.append("missing_solver_log")
    else:
        text = log_path.read_text(encoding="utf-8", errors="replace")
        report["solver_log"] = str(log_path)
        endings = list(re.finditer(r"^End\s*$", text, re.MULTILINE))
        times = list(re.finditer(r"^Time =\s*([-+0-9.eE]+)\s*$", text, re.MULTILINE))
        report["solver_reached_end"] = bool(endings and (not times or endings[-1].start() > times[-1].end()))
        report["residual_control_converged"] = False
        report["floating_point_exception"] = bool(
            re.search(r"Floating point exception(?! trapping enabled)|FOAM_SIGFPE.*signal", text)
        )
        report["fatal_error"] = bool(re.search(r"FOAM FATAL (?:IO )?ERROR", text))
        if report["floating_point_exception"] or report["fatal_error"]:
            reasons.append("solver_fatal_error")
        if not report["solver_reached_end"]:
            reasons.append("solver_not_finished")
        if not times:
            reasons.append("missing_solver_time")
        else:
            final_time = float(times[-1].group(1))
            report["final_time"] = final_time
            end = endings[-1].start() if report["solver_reached_end"] else len(text)
            final_block = text[times[-1].end():end]
            # A previous completed run in an appended log cannot certify the
            # active run. OpenFOAM prints this marker after its last iteration.
            report["residual_control_converged"] = bool(re.search(
                r"^[ \t]*(?:SIMPLE|PIMPLE) solution converged in [1-9]\d* iterations?\.?[ \t]*$",
                final_block, re.MULTILINE,
            ))
            residuals: dict[str, float] = {}
            for field, value in re.findall(
                r"Solving for (\w+), Initial residual =\s*([^,\s]+)", final_block
            ):
                try:
                    residual = float(value)
                except ValueError:
                    residual = float("nan")
                if residual >= 0 and np.isfinite(residual) and np.isfinite(residuals.get(field, 0.0)):
                    residuals[field] = max(residuals.get(field, 0.0), residual)
                else:
                    residuals[field] = float("nan")
            report["final_initial_residuals"] = {
                key: value if np.isfinite(value) else None for key, value in residuals.items()
            }
            if not residuals or not all(np.isfinite(list(residuals.values()))):
                reasons.append("missing_or_nonfinite_residuals")
            if qc_cfg.get("check_final_residuals", True):
                for field, threshold in cfg["solver"].get("residual_control", {}).items():
                    required = {"Ux", "Uz"} if field == "U" else {field}
                    fields = required | ({"Uy", "U"} & residuals.keys() if field == "U" else set())
                    if not required.issubset(residuals) or any(
                            not 0 <= residuals[key] <= float(threshold) for key in fields):
                        reasons.append(f"residual_above_limit_{field}")
        if qc_cfg.get("require_residual_control", True) and not report["residual_control_converged"]:
            reasons.append("residual_control_not_reached")

    # Read QC settings outside the force try-block: a config error must not look like bad CFD data.
    window = int(qc_cfg["force_window"])
    std_limits = {"cl": float(qc_cfg["max_relative_std_cl"]), "cd": float(qc_cfg["max_relative_std_cd"]),
                  "cm": float(qc_cfg.get("max_relative_std_cm", 0.01))}
    try:
        forces = parse_force_coefficients(case_dir)
        force_time = float(forces["Time"][-1])
        report["force_time"] = force_time
        report["force_file"] = str(forces["_path"].item())
        if final_time is not None and not np.isclose(force_time, final_time, rtol=0, atol=1e-8):
            reasons.append("force_solver_time_mismatch")
        if len(forces["Time"]) < max(20, window):
            reasons.append("insufficient_force_history")
        window = min(window, len(forces["Time"]))

        def stats(values: np.ndarray) -> dict[str, float]:
            mean, std = float(np.mean(values)), float(np.std(values))
            mid = len(values) // 2
            drift = abs(float(np.mean(values[mid:]) - np.mean(values[:mid]))) if mid else float("inf")
            return {"mean": mean, "std": std, "relative_std": std / max(abs(mean), 1e-3),
                    "last": float(values[-1]), "half_window_drift": drift}

        report["force_window"] = window
        for field, key, floor in (("Cl", "cl", 0.05), ("Cd", "cd", 0.002),
                                  ("CmPitch", "cm", 0.01)):
            report[key] = stats(forces[field][-window:])
            limit = std_limits[key]
            scale = max(abs(report[key]["mean"]), floor)
            if report[key]["std"] > limit * scale:
                reasons.append(f"unstable_{key}")
            drift_limit = float(qc_cfg.get(f"max_relative_drift_{key}", 2 * limit))
            if report[key]["half_window_drift"] > drift_limit * scale:
                reasons.append(f"drifting_{key}")
        if report["cd"]["mean"] <= 0:
            reasons.append("nonpositive_cd")
    except (FileNotFoundError, ValueError, KeyError) as exc:
        reasons.append("missing_or_invalid_force_coefficients")
        report["force_error"] = str(exc)

    try:
        internal, surface = find_legacy_vtk_pair(case_dir)
        vtk_time = legacy_vtk_time(internal)
        report["vtk_time"] = vtk_time
        report["internal_vtk"], report["surface_vtk"] = str(internal), str(surface)
        if final_time is not None and not np.isclose(vtk_time, final_time, rtol=0, atol=1e-8):
            reasons.append("vtk_solver_time_mismatch")
    except (FileNotFoundError, ValueError) as exc:
        reasons.append("missing_or_invalid_vtk_export")
        report["vtk_error"] = str(exc)

    try:
        yplus = _yplus_record(case_dir)
        report["y_plus"] = yplus[0] if yplus else None
        if yplus is None:
            reasons.append("missing_y_plus")
        else:
            report["y_plus_time"] = yplus[1]
            if final_time is not None and not np.isclose(yplus[1], final_time, rtol=0, atol=1e-8):
                reasons.append("y_plus_solver_time_mismatch")
            limit = float(qc_cfg.get("max_y_plus", cfg.get("mesh", {}).get("max_y_plus", 1.0)))
            report["max_y_plus_limit"] = limit
            if yplus[0]["maximum"] > limit:
                reasons.append("y_plus_above_limit")
    except ValueError as exc:
        reasons.append("invalid_y_plus")
        report["y_plus_error"] = str(exc)

    if qc_cfg.get("require_mesh_validation", True):
        mesh_root = (case_dir / "constant" / "polyMesh").resolve().parent.parent
        parameters = mesh_root / "mesh_parameters.json"
        if not parameters.is_file():
            parameters = case_dir / "mesh_parameters.json"
        try:
            evidence = json.loads(parameters.read_text(encoding="utf-8"))
            report["mesh_quality"] = evidence
            if evidence.get("check_mesh_accepted") is not True:
                reasons.append("mesh_not_validated")
        except (OSError, ValueError) as exc:
            reasons.append("missing_mesh_validation")
            report["mesh_error"] = str(exc)
    report["passed"] = not reasons
    return report


def write_qc_report(case_dir: str | Path, report: dict[str, Any]) -> Path:
    path = Path(case_dir) / "qc.json"
    path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    return path
