"""Reproducible geometry acquisition, augmentation and split grouping.

Similarity groups are connected components under an explicit coordinate-distance
threshold. They prevent near-duplicate leakage; they are not aerodynamic families.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from .airfoil import PreparedAirfoil, prepare_airfoil, read_dat
from .cst import CSTParameters, cosine_spacing


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def geometry_digest(contour: np.ndarray) -> str:
    # Explicit byte order makes this independent of the host architecture.
    return hashlib.sha256(np.round(contour, 10).astype("<f8").tobytes()).hexdigest()


def seeded_key(seed: int, value: str) -> int:
    return int(hashlib.sha256(f"{seed}|{value}".encode()).hexdigest()[:8], 16)


def screen_airfoil(
    name: str, sections: list[np.ndarray], source: str, cfg: dict[str, Any]
) -> PreparedAirfoil:
    if not sections or any(not np.all(np.isfinite(section)) for section in sections):
        raise ValueError("Coordinates must be nonempty and finite")
    airfoil = prepare_airfoil(name, sections, source, cfg)
    if not np.all(np.isfinite(airfoil.contour)) or not np.all(np.isfinite(airfoil.cst.vector())):
        raise ValueError("Normalization or CST fitting produced nonfinite values")
    return airfoil


def locate_aerosandbox_database() -> tuple[Path, str]:
    """Locate package data without importing AeroSandbox or its heavy dependencies."""
    try:
        dist = importlib.metadata.distribution("aerosandbox")
    except importlib.metadata.PackageNotFoundError as exc:
        raise RuntimeError(
            "AeroSandbox is not installed. Supply --database-dir and --source-version "
            "for a local pinned copy, or install the optional geometry dependency."
        ) from exc
    root = Path(dist.locate_file("aerosandbox/geometry/airfoil/airfoil_database"))
    if not root.is_dir():
        raise FileNotFoundError(f"AeroSandbox database was not found at {root}")
    return root, dist.version


def import_database(
    cfg: dict[str, Any],
    output_dir: str | Path,
    *,
    database_dir: str | Path | None = None,
    source_version: str | None = None,
    limit: int = 100,
    seed: int | None = None,
) -> Path:
    """Screen the source, then select a seeded subset of distinct normalized shapes.

    Original .dat bytes are retained so normalization is reproducible. A new,
    empty output directory is required; existing datasets are never replaced.
    """
    if limit < 1:
        raise ValueError("limit must be positive")
    if database_dir is None:
        source_root, installed_version = locate_aerosandbox_database()
        source_version = source_version or installed_version
    else:
        source_root = Path(database_dir).expanduser().resolve()
        if not source_version:
            raise ValueError("A local database requires source_version (release or commit)")
    output = Path(output_dir).expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Import destination must be empty: {output}")
    files = sorted(source_root.rglob("*.dat"))
    if not files:
        raise FileNotFoundError(f"No .dat files in {source_root}")
    seed = int(cfg["project"]["random_seed"] if seed is None else seed)
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    inventory: list[dict[str, str]] = []
    known_shapes: dict[str, str] = {}
    for path in files:
        relative_path = path.relative_to(source_root).as_posix()
        source_sha = sha256_file(path)
        inventory.append({"file": relative_path, "sha256": source_sha})
        record: dict[str, Any] = {"source_file": relative_path, "source_sha256": source_sha}
        try:
            name, sections = read_dat(path)
            foil = screen_airfoil(name, sections, str(path), cfg["airfoils"])
            digest = geometry_digest(foil.contour)
            if digest in known_shapes:
                rejected.append({**record, "reason": "duplicate_normalized_geometry",
                                 "duplicate_of": known_shapes[digest]})
                continue
            known_shapes[digest] = relative_path
            accepted.append({**record, "name": foil.name, "geometry_sha256": digest,
                             "max_thickness_over_c": foil.max_thickness,
                             "max_abs_camber_over_c": foil.max_camber,
                             "cst_fit_rmse_y_over_c": foil.cst_fit_rmse})
        except (ValueError, OSError, IndexError, np.linalg.LinAlgError) as exc:
            rejected.append({**record, "reason": str(exc)})
    selected = sorted(
        accepted, key=lambda row: (seeded_key(seed, row["source_file"]), row["source_file"])
    )[:limit]
    # Fingerprint the full input snapshot, not only the selected geometries.
    inventory_sha = hashlib.sha256(
        json.dumps(inventory, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    report = {
        "schema_version": 1,
        "source": {"kind": "aerosandbox_airfoil_database", "version": source_version,
                   "directory": str(source_root), "inventory_sha256": inventory_sha,
                   "upstream": "https://github.com/peterdsharpe/AeroSandbox"},
        "selection": {"method": "seeded_sha256_order_after_screening", "seed": seed,
                      "requested_limit": limit},
        "screening": {key: cfg["airfoils"][key] for key in (
            "points_per_side", "force_sharp_te", "te_close_start_x_over_c",
            "cst_weights_per_side", "cst_n1", "cst_n2", "min_thickness_over_c",
            "max_thickness_over_c", "max_abs_camber_over_c", "max_cst_fit_rmse")},
        "counts": {"source_files": len(files), "accepted_unique": len(accepted),
                   "selected": len(selected), "rejected": len(rejected)},
        "selected": selected,
        "rejected": rejected,
        "inventory": inventory,
    }
    report["screening"]["use_cst_geometry"] = bool(cfg["airfoils"].get("use_cst_geometry", False))
    output.mkdir(parents=True, exist_ok=True)
    for row in selected:
        # Preserve relative names to prevent same-stem collisions.
        destination = output / row["source_file"]
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source_root / row["source_file"], destination)
    report_path = output / "import_manifest.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    if not selected:
        raise RuntimeError(f"All source airfoils were rejected; see {report_path}")
    return report_path


def perturbed_cst(parent: CSTParameters, rng: np.random.Generator, sigma: float) -> CSTParameters:
    """Small perturbations in the smooth CST basis; screening is still required."""
    return CSTParameters(
        upper_weights=parent.upper_weights + rng.normal(0, sigma, len(parent.upper_weights)),
        lower_weights=parent.lower_weights + rng.normal(0, sigma, len(parent.lower_weights)),
        leading_edge_weight=parent.leading_edge_weight + float(rng.normal(0, sigma)),
        te_thickness=parent.te_thickness,
        n1=parent.n1,
        n2=parent.n2,
    )


def shape_descriptor(contour: np.ndarray, points_per_side: int = 201) -> np.ndarray:
    """Upper/lower ordinates on a fixed grid in chord units, independent of name."""
    contour = np.asarray(contour, dtype=float)
    le = int(np.argmin(contour[:, 0]))
    x = cosine_spacing(points_per_side)
    upper = contour[:le + 1][::-1]
    lower = contour[le:]
    return np.concatenate([np.interp(x, upper[:, 0], upper[:, 1]),
                           np.interp(x, lower[:, 0], lower[:, 1])])


def geometry_groups(
    metadata: list[dict[str, Any]], contours: list[np.ndarray], *, tolerance: float = 0.001
) -> tuple[dict[str, str], dict[str, Any]]:
    """Union explicit parent/curated family links and near-duplicate shapes.

    The near-duplicate distance is maximum absolute surface ordinate difference
    on 201 cosine-spaced points per side. Transitive links are kept together.
    """
    if tolerance < 0 or not np.isfinite(tolerance):
        raise ValueError("near_duplicate_tolerance must be finite and nonnegative")
    if len(metadata) != len(contours) or not metadata:
        raise ValueError("Matching nonempty metadata and contours are required")
    ids = [str(row["airfoil_id"]) for row in metadata]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate airfoil IDs in geometry catalog")
    parents = list(range(len(ids)))

    def find(i: int) -> int:
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    def union(i: int, j: int) -> None:
        parents[find(j)] = find(i)

    indices = {name: i for i, name in enumerate(ids)}
    families: dict[str, int] = {}
    parent_links = 0
    for i, row in enumerate(metadata):
        parent_id = row.get("parent_airfoil_id")
        if parent_id:
            if parent_id not in indices:
                raise ValueError(f"Augmented geometry {ids[i]} has missing parent {parent_id}")
            union(i, indices[parent_id])
            parent_links += 1
        # Only explicit curated labels; never infer families from filenames.
        family = row.get("family_group")
        if family:
            key = str(family)
            if key in families:
                union(i, families[key])
            families[key] = i
    features = np.stack([shape_descriptor(contour) for contour in contours])
    pairs = cKDTree(features).query_pairs(r=tolerance, p=np.inf, output_type="ndarray")
    for i, j in pairs:
        union(int(i), int(j))
    components: dict[int, list[str]] = {}
    for i, name in enumerate(ids):
        components.setdefault(find(i), []).append(name)
    mapping: dict[str, str] = {}
    members: dict[str, list[str]] = {}
    for component in components.values():
        ordered = sorted(component)
        group_id = "geometry-" + hashlib.sha256("|".join(ordered).encode()).hexdigest()[:16]
        members[group_id] = ordered
        mapping.update({name: group_id for name in ordered})
    return mapping, {
        "method": "parent_and_curated_family_links_plus_shape_connected_components",
        "distance": "max_absolute_ordinate_difference_over_c_on_201_cosine_points_per_side",
        "near_duplicate_tolerance_over_c": tolerance,
        "parent_links": parent_links, "near_duplicate_pairs": len(pairs),
        "groups": dict(sorted(members.items())),
        "limitation": "Similarity groups are not established aerodynamic families; "
                      "group membership may change when the geometry catalog changes.",
    }
