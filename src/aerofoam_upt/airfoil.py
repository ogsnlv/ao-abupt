from __future__ import annotations

import csv
import hashlib
import json
import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterable

import numpy as np
from scipy.interpolate import PchipInterpolator

from .cst import CSTParameters, coordinates_from_cst, cosine_spacing, fit_cst


@dataclass(frozen=True)
class PreparedAirfoil:
    name: str
    airfoil_id: str
    contour: np.ndarray
    cst: CSTParameters
    cst_fit_rmse: float
    max_thickness: float
    max_thickness_x: float
    max_camber: float
    min_surface_gap: float
    source: str
    geometry_representation: str = "normalized_coordinates"
    normalized_source_sha256: str = ""
    cst_contour_rmse: float = 0.0

    def metadata(self) -> dict[str, object]:
        return {
            "name": self.name,
            "airfoil_id": self.airfoil_id,
            "source": self.source,
            "cst": self.cst.as_dict(),
            "cst_vector_order": "upper_weights, lower_weights, leading_edge_weight, te_thickness",
            "cst_vector": self.cst.vector().tolist(),
            "cst_fit_rmse_y_over_c": self.cst_fit_rmse,
            "source_cst_fit_rmse_y_over_c": self.cst_fit_rmse,
            "cst_contour_rmse_y_over_c": self.cst_contour_rmse,
            "geometry_representation": self.geometry_representation,
            "normalized_source_sha256": self.normalized_source_sha256,
            "max_thickness_over_c": self.max_thickness,
            "max_thickness_x_over_c": self.max_thickness_x,
            "max_abs_camber_over_c": self.max_camber,
            "minimum_surface_gap_over_c": self.min_surface_gap,
            "coordinate_order": "upper_TE_to_LE_to_lower_TE",
            "coordinate_system": "x/c, z/c",
        }


def sanitize_name(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", name.strip()).strip("_.-")
    return cleaned or "airfoil"


def _stable_id(name: str, contour: np.ndarray) -> str:
    digest = hashlib.sha256(np.round(contour, 10).tobytes()).hexdigest()[:12]
    return f"{sanitize_name(name).lower()}-{digest}"


def _parse_numeric_pair(line: str) -> tuple[float, float] | None:
    parts = [p for p in re.split(r"[\s,;]+", line.strip()) if p]
    if len(parts) != 2:
        return None
    try:
        return float(parts[0]), float(parts[1])
    except ValueError:
        return None


def read_dat(path: str | Path) -> tuple[str, list[np.ndarray]]:
    """Read common Selig and Lednicer coordinate files into numeric sections."""
    path = Path(path)
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    first_pair = _parse_numeric_pair(lines[0]) if lines else None
    name = path.stem if first_pair is not None else (lines[0].strip() if lines else path.stem)
    data_lines = lines if first_pair is not None else lines[1:]
    sections: list[list[tuple[float, float]]] = []
    current: list[tuple[float, float]] = []

    for line in data_lines:
        pair = _parse_numeric_pair(line)
        if pair is None:
            if current:
                sections.append(current)
                current = []
            continue
        # Lednicer files often contain a "number of upper/lower points" row.
        if not current and pair[0] > 1.5 and pair[1] > 1.5:
            continue
        current.append(pair)
    if current:
        sections.append(current)

    if not sections:
        # Some files have no title line.
        pairs = [p for p in (_parse_numeric_pair(line) for line in lines) if p is not None]
        if not pairs:
            raise ValueError(f"No coordinate pairs found in {path}")
        sections = [pairs]
        name = path.stem

    arrays = [np.asarray(section, dtype=float) for section in sections if len(section) >= 2]
    if not arrays:
        raise ValueError(f"No usable coordinate sections found in {path}")
    return name or path.stem, arrays


def _deduplicate_consecutive(points: np.ndarray, tol: float = 1e-12) -> np.ndarray:
    if len(points) <= 1:
        return points
    keep = np.ones(len(points), dtype=bool)
    keep[1:] = np.linalg.norm(np.diff(points, axis=0), axis=1) > tol
    return points[keep]


def _rough_normalize(points: np.ndarray) -> np.ndarray:
    """Normalize translation, rotation, and chord using LE and mean TE estimates."""
    points = np.asarray(points, dtype=float)
    x = points[:, 0]
    xmin, xmax = float(np.min(x)), float(np.max(x))
    if xmax - xmin <= 1e-12:
        raise ValueError("Degenerate airfoil: zero x-extent")

    le_band = points[x <= xmin + 0.002 * (xmax - xmin)]
    te_band = points[x >= xmax - 0.002 * (xmax - xmin)]
    le = le_band.mean(axis=0)
    te = te_band.mean(axis=0)
    chord_vec = te - le
    chord = float(np.linalg.norm(chord_vec))
    if chord <= 1e-12:
        raise ValueError("Degenerate airfoil: LE and TE coincide")

    angle = np.arctan2(chord_vec[1], chord_vec[0])
    c, s = np.cos(-angle), np.sin(-angle)
    rotation = np.array([[c, -s], [s, c]])
    normalized = (points - le) @ rotation.T / chord
    return normalized


def _surface_arrays_from_sections(sections: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Return upper and lower point arrays after rough normalization."""
    if len(sections) >= 2:
        first_two = [np.asarray(section, dtype=float) for section in sections[:2]]
        lengths = [len(section) for section in first_two]
        combined = _rough_normalize(np.vstack(first_two))
        normalized_sections = [combined[: lengths[0]], combined[lengths[0] : lengths[0] + lengths[1]]]
        means = [float(np.mean(section[:, 1])) for section in normalized_sections]
        upper = normalized_sections[int(np.argmax(means))]
        lower = normalized_sections[int(np.argmin(means))]
        return upper, lower

    points = _deduplicate_consecutive(sections[0])
    points = _rough_normalize(points)
    le_index = int(np.argmin(points[:, 0]))

    # Standard Selig ordering has an interior LE and both ends near the TE.
    if 0 < le_index < len(points) - 1:
        first = points[: le_index + 1]
        second = points[le_index:]
        if float(np.mean(first[:, 1])) >= float(np.mean(second[:, 1])):
            return first, second
        return second, first

    # Last-resort point-cloud split around a preliminary camber estimate.
    order = np.argsort(points[:, 0])
    sorted_points = points[order]
    bins = np.linspace(0.0, 1.0, 101)
    upper_pts: list[list[float]] = []
    lower_pts: list[list[float]] = []
    for left, right in zip(bins[:-1], bins[1:]):
        mask = (sorted_points[:, 0] >= left) & (sorted_points[:, 0] <= right)
        local = sorted_points[mask]
        if len(local) == 0:
            continue
        upper_pts.append(local[np.argmax(local[:, 1])].tolist())
        lower_pts.append(local[np.argmin(local[:, 1])].tolist())
    if len(upper_pts) < 10 or len(lower_pts) < 10:
        raise ValueError("Could not identify upper and lower surfaces")
    return np.asarray(upper_pts), np.asarray(lower_pts)


def _unique_sorted_surface(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(points[:, 0])
    x = np.clip(points[order, 0], 0.0, 1.0)
    y = points[order, 1]
    rounded = np.round(x, 12)
    unique_x = np.unique(rounded)
    unique_y = np.array([np.mean(y[rounded == value]) for value in unique_x])
    return unique_x, unique_y


def standardize_airfoil(
    sections: list[np.ndarray],
    n_points_per_side: int = 241,
    force_sharp_te: bool = True,
    te_close_start_x_over_c: float = 0.98,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Normalize and repanel an airfoil.

    Returns ``(contour, y_lower, y_upper)`` on a common cosine-spaced x-grid.
    """
    upper_raw, lower_raw = _surface_arrays_from_sections(sections)

    # Re-normalize both surfaces together so the same transformation is used.
    combined = np.vstack([upper_raw, lower_raw])
    combined_norm = _rough_normalize(combined)
    upper = combined_norm[: len(upper_raw)]
    lower = combined_norm[len(upper_raw) :]

    xu, yu = _unique_sorted_surface(upper)
    xl, yl = _unique_sorted_surface(lower)
    if len(xu) < 4 or len(xl) < 4:
        raise ValueError("Each surface needs at least four distinct chordwise points")

    x = cosine_spacing(n_points_per_side)
    domain_min = max(float(xu[0]), float(xl[0]))
    domain_max = min(float(xu[-1]), float(xl[-1]))
    if domain_min > 0.02 or domain_max < 0.98:
        raise ValueError(
            f"Airfoil surfaces do not span the chord after normalization: [{domain_min}, {domain_max}]"
        )

    upper_interp = PchipInterpolator(xu, yu, extrapolate=True)(x)
    lower_interp = PchipInterpolator(xl, yl, extrapolate=True)(x)

    # Enforce exact LE coincidence and consistent upper/lower classification.
    le_mean = 0.5 * (upper_interp[0] + lower_interp[0])
    upper_interp -= le_mean * (1.0 - x)
    lower_interp -= le_mean * (1.0 - x)
    camber = 0.5 * (upper_interp + lower_interp)
    thickness = upper_interp - lower_interp
    if np.nanmax(thickness) <= 0:
        upper_interp, lower_interp = lower_interp, upper_interp
        camber = 0.5 * (upper_interp + lower_interp)
        thickness = upper_interp - lower_interp

    if force_sharp_te:
        start = float(te_close_start_x_over_c)
        if not 0.5 < start < 1.0:
            raise ValueError("te_close_start_x_over_c must lie in (0.5, 1)")
        u = np.clip((x - start) / (1.0 - start), 0.0, 1.0)
        taper = 1.0 - (3.0 * u**2 - 2.0 * u**3)
        thickness = thickness * taper
        # Chord normalization places mean TE on the chord line; remove any
        # residual numerical offset smoothly over the same interval.
        te_camber = float(camber[-1])
        camber = camber - te_camber * (3.0 * u**2 - 2.0 * u**3)

    y_upper = camber + 0.5 * thickness
    y_lower = camber - 0.5 * thickness
    y_upper[0] = y_lower[0] = 0.0
    if force_sharp_te:
        y_upper[-1] = y_lower[-1] = 0.0

    contour = np.column_stack(
        [
            np.concatenate([x[::-1], x[1:]]),
            np.concatenate([y_upper[::-1], y_lower[1:]]),
        ]
    )
    return contour, y_lower, y_upper


def prepare_airfoil(
    name: str,
    sections: list[np.ndarray],
    source: str,
    cfg: dict[str, object],
) -> PreparedAirfoil:
    contour, y_lower, y_upper = standardize_airfoil(
        sections,
        n_points_per_side=int(cfg["points_per_side"]),
        force_sharp_te=bool(cfg["force_sharp_te"]),
        te_close_start_x_over_c=float(cfg["te_close_start_x_over_c"]),
    )
    x = cosine_spacing(int(cfg["points_per_side"]))
    thickness = y_upper - y_lower
    camber = 0.5 * (y_upper + y_lower)

    if np.min(thickness[1:-1]) <= -1e-8:
        raise ValueError("Upper and lower surfaces cross")
    max_thickness = float(np.max(thickness))
    if not float(cfg["min_thickness_over_c"]) <= max_thickness <= float(cfg["max_thickness_over_c"]):
        raise ValueError(f"Maximum thickness {max_thickness:.5f} outside configured limits")
    max_camber = float(np.max(np.abs(camber)))
    if max_camber > float(cfg["max_abs_camber_over_c"]):
        raise ValueError(f"Maximum absolute camber {max_camber:.5f} exceeds configured limit")

    cst, rmse = fit_cst(
        contour,
        n_weights_per_side=int(cfg["cst_weights_per_side"]),
        n1=float(cfg["cst_n1"]),
        n2=float(cfg["cst_n2"]),
        use_leading_edge_modification=True,
        constrain_nonnegative_te=True,
    )
    source_sha = hashlib.sha256(np.round(contour, 10).astype("<f8").tobytes()).hexdigest()
    representation = "normalized_coordinates"
    if bool(cfg.get("use_cst_geometry", False)):
        # A sharp-TE mesh cannot use the nonzero TE returned by an unconstrained
        # least-squares fit. Recompute the reported error for the actual CST used.
        if bool(cfg["force_sharp_te"]):
            cst = replace(cst, te_thickness=0.0)
        reconstructed = coordinates_from_cst(cst, n_points_per_side=int(cfg["points_per_side"]))
        rmse = float(np.sqrt(np.mean((reconstructed[:, 1] - contour[:, 1]) ** 2)))
        contour = reconstructed
        midpoint = (len(contour) - 1) // 2
        y_upper = contour[:midpoint + 1, 1][::-1]
        y_lower = contour[midpoint:, 1]
        thickness = y_upper - y_lower
        camber = 0.5 * (y_upper + y_lower)
        max_thickness = float(np.max(thickness))
        max_camber = float(np.max(np.abs(camber)))
        if not np.all(np.isfinite(contour)) or np.min(thickness[1:-1]) <= -1e-8:
            raise ValueError("Reconstructed CST geometry is nonfinite or has crossing surfaces")
        if not float(cfg["min_thickness_over_c"]) <= max_thickness <= float(cfg["max_thickness_over_c"]):
            raise ValueError("Reconstructed CST thickness lies outside configured limits")
        if max_camber > float(cfg["max_abs_camber_over_c"]):
            raise ValueError("Reconstructed CST camber exceeds configured limit")
        representation = "cst"
    if rmse > float(cfg["max_cst_fit_rmse"]):
        raise ValueError(f"CST fit RMSE {rmse:.6g} exceeds configured limit")

    airfoil_id = _stable_id(name, contour)
    return PreparedAirfoil(
        name=sanitize_name(name),
        airfoil_id=airfoil_id,
        contour=contour,
        cst=cst,
        cst_fit_rmse=rmse,
        max_thickness=max_thickness,
        max_thickness_x=float(x[int(np.argmax(thickness))]),
        max_camber=max_camber,
        min_surface_gap=float(np.min(thickness[1:-1])),
        source=source,
        geometry_representation=representation,
        normalized_source_sha256=source_sha,
        cst_contour_rmse=0.0 if representation == "cst" else rmse,
    )


def write_dat(path: str | Path, name: str, contour: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        stream.write(f"{name}\n")
        for x, y in contour:
            stream.write(f"{x:.12f} {y:.12f}\n")


def write_obj_ribbon(
    path: str | Path,
    contour: np.ndarray,
    span_thickness: float = 0.2,
) -> None:
    """Write a closed extruded airfoil side surface as an OBJ triSurface."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pts = np.asarray(contour, dtype=float)
    if np.linalg.norm(pts[0] - pts[-1]) < 1e-10:
        pts = pts[:-1]
    half = 0.5 * float(span_thickness)

    with path.open("w", encoding="utf-8") as stream:
        stream.write("o airfoil\n")
        for y_span in (-half, half):
            for x, z in pts:
                stream.write(f"v {x:.12f} {y_span:.12f} {z:.12f}\n")
        n = len(pts)
        for i in range(n):
            j = (i + 1) % n
            a, b = i + 1, j + 1
            c, d = n + j + 1, n + i + 1
            stream.write(f"f {a} {b} {c}\n")
            stream.write(f"f {a} {c} {d}\n")


def write_prepared_airfoil(directory: str | Path, airfoil: PreparedAirfoil) -> None:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    write_dat(directory / "geometry.dat", airfoil.name, airfoil.contour)
    write_obj_ribbon(directory / "airfoil.obj", airfoil.contour)
    (directory / "metadata.json").write_text(
        json.dumps(airfoil.metadata(), indent=2, sort_keys=True), encoding="utf-8"
    )
    np.savez_compressed(
        directory / "geometry.npz",
        contour=airfoil.contour.astype(np.float64),
        cst_vector=airfoil.cst.vector().astype(np.float64),
    )


def load_cst_csv(path: str | Path, n_weights: int) -> Iterable[tuple[str, CSTParameters]]:
    """Yield CST airfoils from a CSV with upper_i/lower_i columns."""
    with Path(path).open("r", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            name = row.get("name") or row.get("airfoil") or "generated"
            upper = np.array([float(row[f"upper_{i}"]) for i in range(n_weights)])
            lower = np.array([float(row[f"lower_{i}"]) for i in range(n_weights)])
            le = float(row.get("leading_edge_weight", 0.0) or 0.0)
            te = float(row.get("te_thickness", row.get("TE_thickness", 0.0)) or 0.0)
            yield name, CSTParameters(upper, lower, le, te)


def sections_from_cst(params: CSTParameters, n_points_per_side: int) -> list[np.ndarray]:
    return [coordinates_from_cst(params, n_points_per_side=n_points_per_side)]
