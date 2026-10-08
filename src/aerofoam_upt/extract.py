from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from .config import ensure_project_dirs
from .cst import CSTParameters, surfaces_from_cst
from .physics import solver_family_metadata
from .qc import evaluate_case, parse_force_coefficients
from .vtk_legacy import VTKMesh, find_legacy_vtk_pair, legacy_vtk_time, read_legacy_vtk

FLOW_CONVENTION = "positive_alpha_positive_z_v1"


def _cell_centres(mesh: VTKMesh) -> np.ndarray:
    return np.asarray([np.mean(mesh.points[cell], axis=0) for cell in mesh.cells])


def _cell_array(mesh: VTKMesh, name: str) -> np.ndarray:
    if name in mesh.cell_data:
        result = np.asarray(mesh.cell_data[name])
    elif name in mesh.point_data:
        point_values = np.asarray(mesh.point_data[name])
        result = np.asarray([np.mean(point_values[cell], axis=0) for cell in mesh.cells])
    else:
        available = sorted(set(mesh.point_data) | set(mesh.cell_data))
        raise KeyError(f"Field {name!r} not found; available fields: {available}")
    if result.ndim == 2 and result.shape[1] == 1:
        result = result[:, 0]
    return result


def _find_vtk_files(case_dir: Path) -> tuple[Path, Path]:
    return find_legacy_vtk_pair(case_dir)


def _surface_geometry(mesh: VTKMesh) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    centres: list[np.ndarray] = []
    areas: list[float] = []
    normals: list[np.ndarray] = []
    for cell in mesh.cells:
        vertices = mesh.points[cell]
        centre = vertices.mean(axis=0)
        # Newell area vector for a general polygon.
        area_vector = np.zeros(3)
        for p, q in zip(vertices, np.roll(vertices, -1, axis=0)):
            area_vector += np.cross(p, q)
        area_vector *= 0.5
        centres.append(centre)
        area = float(np.linalg.norm(area_vector))
        if not np.isfinite(area) or area <= 0:
            raise ValueError("Non-positive or non-finite surface polygon area")
        areas.append(area)
        # OpenFOAM boundary polygons point out of the fluid, into the body.
        normals.append(-area_vector / area)
    return np.asarray(centres), np.asarray(areas), np.asarray(normals)


def _body_normals_from_cst(
    xy: np.ndarray,
    params: CSTParameters,
) -> tuple[np.ndarray, np.ndarray]:
    x = np.clip(xy[:, 0], 0.0, 1.0)
    eps = 1e-5
    xm = np.clip(x - eps, 0.0, 1.0)
    xp = np.clip(x + eps, 0.0, 1.0)
    lower, upper = surfaces_from_cst(params, x)
    lower_m, upper_m = surfaces_from_cst(params, xm)
    lower_p, upper_p = surfaces_from_cst(params, xp)
    camber = 0.5 * (lower + upper)
    is_upper = xy[:, 1] >= camber
    dy_upper = (upper_p - upper_m) / np.maximum(xp - xm, 1e-12)
    dy_lower = (lower_p - lower_m) / np.maximum(xp - xm, 1e-12)

    normals = np.zeros_like(xy)
    normals[is_upper] = np.column_stack([-dy_upper[is_upper], np.ones(np.sum(is_upper))])
    normals[~is_upper] = np.column_stack([dy_lower[~is_upper], -np.ones(np.sum(~is_upper))])
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    return normals, is_upper


def _integrate_surface(
    cp: np.ndarray,
    ctau: np.ndarray,
    normals: np.ndarray,
    ds_over_c: np.ndarray,
    drag_dir_xz: np.ndarray,
    lift_dir_xz: np.ndarray,
    surface_xy: np.ndarray,
) -> dict[str, float]:
    face_force = (-cp[:, None] * normals + ctau) * ds_over_c[:, None]
    force = np.sum(face_force, axis=0)
    # Positive y pitch axis and quarter-chord reference match forceCoeffs.
    moment = np.sum(surface_xy[:, 1] * face_force[:, 0]
                    - (surface_xy[:, 0] - 0.25) * face_force[:, 1])
    return {"cd": float(force @ drag_dir_xz), "cl": float(force @ lift_dir_xz),
            "cm": float(moment)}


def _require_finite(name: str, values: np.ndarray) -> None:
    if values.size == 0 or not np.all(np.isfinite(values)):
        raise ValueError(f"Empty or non-finite {name}; refusing to discard invalid CFD labels")


def _pressure_and_shear_scales(case: dict[str, Any]) -> tuple[float, float]:
    """Return (pressure reference, stress scale) in the solver field's units."""
    fidelity = solver_family_metadata(case["solver_family"])
    if any(case.get(key) != value for key, value in fidelity.items()):
        raise ValueError("Case pressure/shear conventions disagree with its solver family")
    if case["solver_family"] == "incompressible_steady_rans":
        # Both p and wallShearStress have units m²/s² in simpleFoam. Density
        # cancels when converting either quantity to an aerodynamic coefficient.
        return 0.0, 0.5 * float(case["velocity_m_s"]) ** 2
    return float(case["pressure_Pa"]), float(case["dynamic_pressure_Pa"])


def _sample_volume(
    xy: np.ndarray,
    max_points: int,
    seed: int,
    geometry_xy: np.ndarray,
    fractions: tuple[float, float, float],
) -> np.ndarray:
    n = len(xy)
    if n <= max_points:
        return np.arange(n)
    rng = np.random.default_rng(seed)
    tree = cKDTree(geometry_xy)
    distance, _ = tree.query(xy, k=1)
    near_pool = np.flatnonzero(distance < 0.35)
    wake_pool = np.flatnonzero((xy[:, 0] > 0.7) & (xy[:, 0] < 12.0) & (np.abs(xy[:, 1]) < 2.5))
    all_pool = np.arange(n)

    counts = [int(max_points * fraction) for fraction in fractions]
    counts[-1] = max_points - counts[0] - counts[1]
    selected: list[np.ndarray] = []
    used = np.zeros(n, dtype=bool)
    for pool, count in zip((near_pool, wake_pool, all_pool), counts):
        available = pool[~used[pool]]
        take = min(count, len(available))
        if take:
            choice = rng.choice(available, size=take, replace=False)
            selected.append(choice)
            used[choice] = True
    remaining = max_points - sum(len(part) for part in selected)
    if remaining:
        available = all_pool[~used]
        choice = rng.choice(available, size=remaining, replace=False)
        selected.append(choice)
    return np.concatenate(selected)


def extract_case(
    case_dir: str | Path, result_path: str | Path, cfg: dict[str, Any],
    allow_failed_qc: bool = False,
) -> dict[str, Any]:
    case_dir = Path(case_dir)
    result_path = Path(result_path)
    case = json.loads((case_dir / "case.json").read_text(encoding="utf-8"))
    if case.get("flow_convention") != FLOW_CONVENTION:
        raise ValueError("Case uses an absent or obsolete alpha convention; regenerate the CFD case")
    fidelity = {**solver_family_metadata(cfg["solver"]["family"]),
                "turbulence_model": cfg["solver"]["turbulence_model"]}
    if any(case.get(key) != value for key, value in fidelity.items()):
        raise ValueError("Case solver family, turbulence_model or field units differ from the extraction configuration")
    # The tag describes the equations actually solved, not merely today's YAML.
    # Reject legacy/mismatched diagnostics too rather than guessing their model.
    turbulence_text = (case_dir / "constant/turbulenceProperties").read_text(encoding="utf-8")
    turbulence_text = re.sub(r"/\*.*?\*/|//[^\n]*", "", turbulence_text, flags=re.DOTALL)
    models = re.findall(r"\bRASModel\s+(\w+)\s*;", turbulence_text)
    if models != [fidelity["turbulence_model"]]:
        raise ValueError("Case turbulence_model disagrees with constant/turbulenceProperties RASModel")
    qc_report = evaluate_case(case_dir, cfg)
    if not qc_report["passed"] and not allow_failed_qc:
        raise ValueError(f"Case failed current QC: {qc_report['reasons']}")
    airfoil_dir = Path(case["airfoil_dir"])
    if not airfoil_dir.exists():
        airfoil_dir = Path(cfg["project"]["root"]) / "airfoils" / case["airfoil_id"]
    airfoil_meta = json.loads((airfoil_dir / "metadata.json").read_text(encoding="utf-8"))
    geometry_npz = np.load(airfoil_dir / "geometry.npz")
    geometry_xy = geometry_npz["contour"].astype(np.float64)
    cst_vector = geometry_npz["cst_vector"].astype(np.float64)
    cst = CSTParameters.from_mapping(airfoil_meta["cst"])

    internal_path, surface_path = _find_vtk_files(case_dir)
    volume_mesh = read_legacy_vtk(internal_path)
    surface_mesh = read_legacy_vtk(surface_path)

    chord = float(case["chord_m"])
    span = float(case["extrusion_thickness_m"])
    p_reference, stress_scale = _pressure_and_shear_scales(case)
    u_inf = float(case["velocity_m_s"])
    if not all(np.isfinite([chord, span, stress_scale, p_reference, u_inf])) or min(chord, span, stress_scale, u_inf) <= 0:
        raise ValueError("Invalid positive reference scales in case metadata")

    volume_centres = _cell_array(volume_mesh, "C") if "C" in volume_mesh.cell_data or "C" in volume_mesh.point_data else _cell_centres(volume_mesh)
    p_volume = _cell_array(volume_mesh, "p")
    u_volume = _cell_array(volume_mesh, "U")
    vort_volume = _cell_array(volume_mesh, "vorticity")
    volume_xy = volume_centres[:, [0, 2]] / chord
    volume_cp = (p_volume - p_reference) / stress_scale
    volume_velocity = u_volume[:, [0, 2]] / u_inf
    volume_vorticity = vort_volume[:, 1] * chord / u_inf

    box = list(map(float, cfg["postprocess"]["volume_box_chords"]))
    in_box = (
        (volume_xy[:, 0] >= box[0])
        & (volume_xy[:, 0] <= box[1])
        & (volume_xy[:, 1] >= box[2])
        & (volume_xy[:, 1] <= box[3])
    )
    for name, values in (("volume coordinates", volume_xy), ("volume pressure", volume_cp),
                         ("volume velocity", volume_velocity), ("volume vorticity", volume_vorticity)):
        _require_finite(name, values)
    keep = np.flatnonzero(in_box)
    if not len(keep):
        raise ValueError("No volume cells inside the configured extraction box")
    volume_xy = volume_xy[keep]
    volume_cp = volume_cp[keep]
    volume_velocity = volume_velocity[keep]
    volume_vorticity = volume_vorticity[keep]

    max_volume = int(cfg["postprocess"]["max_volume_points_per_case"])
    fractions = (
        float(cfg["postprocess"]["near_surface_fraction"]),
        float(cfg["postprocess"]["wake_fraction"]),
        float(cfg["postprocess"]["random_fraction"]),
    )
    seed = int(case["case_id"][:16], 16) % (2**32)
    volume_idx = _sample_volume(volume_xy, max_volume, seed, geometry_xy, fractions)
    volume_xy = volume_xy[volume_idx]
    volume_cp = volume_cp[volume_idx]
    volume_velocity = volume_velocity[volume_idx]
    volume_vorticity = volume_vorticity[volume_idx]

    surface_centres, face_areas, face_normals = _surface_geometry(surface_mesh)
    p_surface = _cell_array(surface_mesh, "p")
    tau_surface = _cell_array(surface_mesh, "wallShearStress")
    y_plus = _cell_array(surface_mesh, "yPlus")

    surface_xy = surface_centres[:, [0, 2]] / chord
    surface_ds_over_c = face_areas / (span * chord)
    surface_cp = (p_surface - p_reference) / stress_scale
    # OpenCFD wallShearStress is traction on the fluid, so body traction is its
    # negative. This physical sign is fixed, never fitted to force coefficients.
    surface_ctau = -tau_surface[:, [0, 2]] / stress_scale
    surface_normals = face_normals[:, [0, 2]]
    reference_normals, is_upper = _body_normals_from_cst(surface_xy, cst)
    if np.any(np.sum(surface_normals * reference_normals, axis=1) <= 0):
        raise ValueError("VTK wall face orientation disagrees with body-outward normals")
    if not np.allclose(np.linalg.norm(surface_normals, axis=1), 1.0, atol=1e-7):
        raise ValueError("Surface normals are not planar in the x-z plane")
    closure = np.linalg.norm(np.sum(surface_normals * surface_ds_over_c[:, None], axis=0))
    if closure > 1e-6:
        raise ValueError(f"Surface is not closed: normalized area-vector imbalance {closure}")
    for name, values in (("geometry", geometry_xy), ("CST parameters", cst_vector),
                         ("surface pressure", surface_cp), ("surface traction", surface_ctau),
                         ("surface yPlus", y_plus)):
        _require_finite(name, values)
    yplus_limit = float(cfg["solver"]["convergence"].get("max_y_plus", cfg["mesh"].get("max_y_plus", 1.0)))
    if np.min(y_plus) < 0 or np.max(y_plus) > yplus_limit:
        raise ValueError(f"Surface yPlus lies outside [0, {yplus_limit}]")

    # Sort by the nearest canonical geometry point. This produces deterministic
    # TE-upper -> LE -> TE-lower ordering without relying on VTK cell ordering.
    geometry_tree = cKDTree(geometry_xy)
    _, contour_index = geometry_tree.query(surface_xy, k=1)
    order = np.argsort(contour_index, kind="stable")
    surface_xy = surface_xy[order]
    surface_ds_over_c = surface_ds_over_c[order]
    surface_cp = surface_cp[order]
    surface_ctau = surface_ctau[order]
    surface_normals = surface_normals[order]
    y_plus = y_plus[order]
    is_upper = is_upper[order]

    forces = parse_force_coefficients(case_dir)
    vtk_time = legacy_vtk_time(internal_path)
    if not np.isclose(forces["Time"][-1], vtk_time, rtol=0, atol=1e-8):
        raise ValueError("Force history endpoint does not match exported field time")
    # The fields are a final steady snapshot, so use matching final coefficients.
    target_cl, target_cd, target_cm = (float(forces[key][-1]) for key in ("Cl", "Cd", "CmPitch"))
    drag_dir_xz = np.array([case["drag_dir_0"], case["drag_dir_2"]], dtype=float)
    lift_dir_xz = np.array([case["lift_dir_0"], case["lift_dir_2"]], dtype=float)
    expected_drag = np.array([case["cos_alpha"], case["sin_alpha"]])
    expected_lift = np.array([-case["sin_alpha"], case["cos_alpha"]])
    if not np.allclose(drag_dir_xz, expected_drag) or not np.allclose(lift_dir_xz, expected_lift):
        raise ValueError("Case force directions disagree with its positive-alpha convention")
    integrated = _integrate_surface(
        surface_cp,
        surface_ctau,
        surface_normals,
        surface_ds_over_c,
        drag_dir_xz,
        lift_dir_xz,
        surface_xy,
    )
    integration_error = {}
    integration_tolerance = {}
    for key, target, default_atol in (("cl", target_cl, 5e-4), ("cd", target_cd, 5e-5),
                                      ("cm", target_cm, 5e-4)):
        error = abs(integrated[key] - target)
        atol = float(cfg["postprocess"].get(f"integration_abs_tolerance_{key}", default_atol))
        rtol = float(cfg["postprocess"].get("integration_relative_tolerance", 0.005))
        tolerance = atol + rtol * abs(target)
        integration_error[key], integration_tolerance[key] = error, tolerance
        if not np.isfinite(error) or error > tolerance:
            raise ValueError(f"Surface integration {key} error {error:.6g} exceeds {tolerance:.6g}")

    condition = np.array(
        [
            case["log10_reynolds"],
            case["mach"],
            case["sin_alpha"],
            case["cos_alpha"],
            case["log10_turbulence_intensity"],
        ],
        dtype=np.float64,
    )
    _require_finite("condition", condition)

    result_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = result_path.with_name(result_path.name + ".tmp")
    with temporary_path.open("wb") as stream:
        np.savez_compressed(
            stream,
            flow_convention=np.array(FLOW_CONVENTION),
            solver_family=np.array(fidelity["solver_family"]),
            turbulence_model=np.array(fidelity["turbulence_model"]),
            pressure_convention=np.array(fidelity["pressure_convention"]),
            wall_shear_convention=np.array(fidelity["wall_shear_convention"]),
            qc_passed=np.array(bool(qc_report["passed"])),
            geometry_xy=geometry_xy.astype(np.float32),
            cst_vector=cst_vector.astype(np.float32),
            condition=condition.astype(np.float32),
            surface_xy=surface_xy.astype(np.float32),
            surface_normal=surface_normals.astype(np.float32),
            surface_ds_over_c=surface_ds_over_c.astype(np.float32),
            surface_cp=surface_cp.astype(np.float32),
            surface_ctau=surface_ctau.astype(np.float32),
            surface_y_plus=y_plus.astype(np.float32),
            surface_is_upper=is_upper.astype(np.uint8),
            volume_xy=volume_xy.astype(np.float32),
            volume_cp=volume_cp.astype(np.float32),
            volume_velocity=volume_velocity.astype(np.float32),
            volume_vorticity=volume_vorticity.astype(np.float32),
            coefficients=np.array([target_cl, target_cd, target_cm], dtype=np.float32),
            integrated_coefficients=np.array([integrated["cl"], integrated["cd"]], dtype=np.float32),
        )
    # Validate the serialized float32 representation, including overflow during
    # conversion, before publishing a sample or recording its integrity hash.
    with np.load(temporary_path, allow_pickle=False) as sample:
        for name in sample.files:
            values = sample[name]
            if np.issubdtype(values.dtype, np.number):
                _require_finite(f"serialized {name}", values)
        if sample["flow_convention"].item() != FLOW_CONVENTION:
            raise ValueError("Serialized sample has an incompatible flow convention")
        if any(sample[key].item() != fidelity[key] for key in
               ("solver_family", "turbulence_model", "pressure_convention", "wall_shear_convention")):
            raise ValueError("Serialized sample has incompatible physical-field conventions")
        if not np.allclose(sample["coefficients"], [target_cl, target_cd, target_cm]):
            raise ValueError("Serialized coefficients disagree with the final CFD snapshot")
    result_sha256 = hashlib.sha256(temporary_path.read_bytes()).hexdigest()
    temporary_path.replace(result_path)

    report = {
        **fidelity,
        "case_id": case["case_id"],
        "airfoil_id": case["airfoil_id"],
        "result_path": str(result_path.resolve()),
        "result_sha256": result_sha256,
        "internal_vtk": str(internal_path.resolve()),
        "surface_vtk": str(surface_path.resolve()),
        "n_geometry": len(geometry_xy),
        "n_surface": len(surface_xy),
        "n_volume": len(volume_xy),
        "flow_convention": FLOW_CONVENTION,
        "qc_passed": bool(qc_report["passed"]),
        "field_time": vtk_time,
        "wall_shear_sign_applied": -1.0,
        "reference_coefficients": {"cl": target_cl, "cd": target_cd, "cm": target_cm},
        "surface_integrated_coefficients": integrated,
        "integration_abs_error": integration_error,
        "integration_tolerance": integration_tolerance,
        "force_window_mean": {key: qc_report[key]["mean"] for key in ("cl", "cd", "cm")
                              if key in qc_report},
        "max_y_plus": float(np.max(y_plus)),
    }
    result_path.with_suffix(".json").write_text(
        json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
    )
    return report


def extract_cases(
    cfg: dict[str, Any],
    split: str | None = None,
    limit: int | None = None,
    include_failed_qc: bool = False,
) -> Path:
    paths = ensure_project_dirs(cfg)
    manifest_path = paths["manifests"] / "cases.csv"
    frame = pd.read_csv(manifest_path)
    for column in ("result_path", "result_sha256", "extraction_error"):
        frame[column] = frame[column].astype("string") if column in frame else pd.Series(pd.NA, index=frame.index, dtype="string")
    selected = frame if include_failed_qc else frame[frame["status"] == "complete"]
    if split is not None:
        selected = selected[selected["split"] == split]
    if limit is not None:
        selected = selected.head(limit)
    if selected.empty:
        raise ValueError("No completed CFD cases match the extraction filters")

    failures: list[dict[str, str]] = []
    for index, row in selected.iterrows():
        case_dir = Path(row["case_dir"])
        if not case_dir.exists():
            case_dir = paths["cases"] / str(row["case_id"])
        result_path = paths["results"] / f"{row['case_id']}.npz"
        try:
            report = extract_case(case_dir, result_path, cfg, allow_failed_qc=include_failed_qc)
            frame.loc[index, "result_path"] = str(result_path.resolve())
            frame.loc[index, "result_sha256"] = report["result_sha256"]
            for coefficient in ("cl", "cd", "cm"):
                frame.loc[index, coefficient] = report["reference_coefficients"][coefficient]
            frame.loc[index, "status"] = "extracted" if report["qc_passed"] else "extracted_failed_qc"
            frame.loc[index, "surface_integration_error_cl"] = report["integration_abs_error"]["cl"]
            frame.loc[index, "surface_integration_error_cd"] = report["integration_abs_error"]["cd"]
            frame.loc[index, "max_y_plus"] = report["max_y_plus"]
        except Exception as exc:  # per-case isolation is intentional for campaigns
            failures.append({"case_id": str(row["case_id"]), "error": repr(exc)})
            frame.loc[index, "status"] = "extraction_failed"
            frame.loc[index, "extraction_error"] = repr(exc)

    frame.to_csv(manifest_path, index=False)
    (paths["logs"] / "extraction_failures.json").write_text(
        json.dumps(failures, indent=2), encoding="utf-8"
    )
    return manifest_path
