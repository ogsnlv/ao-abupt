from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .airfoil import (
    read_dat,
    sections_from_cst,
    write_prepared_airfoil,
)
from .config import ensure_project_dirs
from .geometry_catalog import (
    geometry_digest,
    perturbed_cst,
    screen_airfoil,
    seeded_key,
    sha256_file,
)
from .naca import naca4_coordinates


def prepare_airfoils(cfg: dict[str, Any], overwrite: bool = False) -> Path:
    paths = ensure_project_dirs(cfg)
    airfoil_cfg = cfg["airfoils"]
    candidates: list[tuple[str, list, str, dict[str, Any]]] = []

    input_dir = Path(airfoil_cfg["input_dir"])
    import_manifest_path = input_dir / "import_manifest.json"
    imported: dict[str, dict[str, Any]] = {}
    imported_source: dict[str, Any] = {}
    pinned = import_manifest_path.exists()
    manifest_hash = airfoil_cfg.get("import_manifest_sha256")
    expected_sources = airfoil_cfg.get("expected_pinned_sources")
    if not pinned and (manifest_hash or expected_sources):
        raise FileNotFoundError(f"Required pinned import manifest is missing: {import_manifest_path}")
    if pinned:
        if manifest_hash and sha256_file(import_manifest_path) != manifest_hash:
            raise ValueError(f"Pinned import manifest hash differs: {import_manifest_path}")
        import_manifest = json.loads(import_manifest_path.read_text(encoding="utf-8"))
        imported = {row["source_file"]: row for row in import_manifest["selected"]}
        imported_source = import_manifest["source"]
        if not imported or len(imported) != len(import_manifest["selected"]):
            raise ValueError("Pinned import must contain unique, nonempty source files")
        if expected_sources is not None and len(imported) != expected_sources:
            raise ValueError(f"Expected {expected_sources} pinned sources, found {len(imported)}")
    coordinate_paths = sorted(input_dir.glob(airfoil_cfg["include_glob"]))
    found = {path.relative_to(input_dir).as_posix() for path in coordinate_paths}
    families = airfoil_cfg.get("family_groups", {})
    if not isinstance(families, dict) or set(families) - found or any(
            not isinstance(label, str) or not label.strip() for label in families.values()):
        raise ValueError("airfoils.family_groups must map known coordinate files to nonempty labels")
    if pinned:
        missing = sorted(set(imported) - found)
        if missing:
            raise FileNotFoundError(f"Pinned import files are missing or excluded by include_glob: {missing}")
    for path in coordinate_paths:
        try:
            source_sha = sha256_file(path)
            relative_path = path.relative_to(input_dir).as_posix()
            provenance: dict[str, Any] = {"kind": "coordinate_file", "sha256": source_sha}
            if pinned:
                if relative_path not in imported:
                    raise ValueError("File is not in the pinned import manifest")
                if source_sha != imported[relative_path]["source_sha256"]:
                    raise ValueError("Source hash differs from the pinned import manifest")
                provenance.update({"database": imported_source, "source_file": relative_path})
            if relative_path in families:
                provenance["family_group"] = families[relative_path]
            name, sections = read_dat(path)
            candidates.append((name, sections, str(path.resolve()), provenance))
        except (ValueError, OSError, IndexError, KeyError) as exc:
            candidates.append((path.stem, [], f"ERROR:{path.resolve()}:{exc!r}", {}))

    rejections_path = paths["logs"] / "preparation_rejections.json"
    if pinned:
        failures = [{"name": name, "source": source, "reason": source.split(":", 2)[-1]}
                    for name, _, source, _ in candidates if source.startswith("ERROR:")]
        if failures:
            rejections_path.write_text(json.dumps(failures, indent=2, sort_keys=True), encoding="utf-8")
            raise RuntimeError(f"All candidate processing stopped on pinned input error: {failures[0]['reason']}")

    for code in airfoil_cfg.get("naca_codes", []):
        name = f"NACA{str(code).zfill(4)}"
        contour = naca4_coordinates(
            str(code),
            n_points_per_side=int(airfoil_cfg["points_per_side"]),
            closed_te=True,
        )
        candidates.append((name, [contour], f"generated:{name}",
                           {"kind": "naca4", "code": str(code).zfill(4)}))

    if not candidates:
        raise ValueError("No .dat or NACA airfoils were configured")

    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, str]] = []
    seen_ids: set[str] = set()
    parents = []
    seen_shapes: set[str] = set()

    def persist(airfoil, provenance, parent_id=None):
        output_dir = paths["airfoils"] / airfoil.airfoil_id
        row = airfoil.metadata()
        row["geometry_sha256"] = geometry_digest(airfoil.contour)
        row["provenance"] = provenance
        if provenance.get("family_group"):
            row["family_group"] = provenance["family_group"]
        if provenance.get("source_file"):
            expected_digest = imported[provenance["source_file"]].get("geometry_sha256")
            if expected_digest and row["geometry_sha256"] != expected_digest:
                raise ValueError(f"Prepared geometry differs from pinned import for {airfoil.airfoil_id}")
        if parent_id:
            row["parent_airfoil_id"] = parent_id
        if output_dir.exists() and not overwrite:
            # Re-running preparation must not silently replace stored geometry.
            metadata_path = output_dir / "metadata.json"
            with np.load(output_dir / "geometry.npz") as existing:
                if geometry_digest(existing["contour"]) != row["geometry_sha256"]:
                    raise ValueError(f"Existing geometry differs in {output_dir}")
                if existing["cst_vector"].shape != airfoil.cst.vector().shape or not np.allclose(
                    existing["cst_vector"], airfoil.cst.vector(), atol=1e-12, rtol=1e-12
                ):
                    raise ValueError(f"Existing CST representation differs in {output_dir}")
            stored = json.loads(metadata_path.read_text(encoding="utf-8"))
            if any(stored.get(key) != row.get(key) for key in (
                    "airfoil_id", "geometry_sha256", "parent_airfoil_id", "provenance", "family_group")):
                raise ValueError(f"Existing geometry provenance differs in {output_dir}")
        else:
            if output_dir.exists():
                shutil.rmtree(output_dir)
            write_prepared_airfoil(output_dir, airfoil)
            (output_dir / "metadata.json").write_text(
                json.dumps(row, indent=2, sort_keys=True), encoding="utf-8"
            )
        row["directory"] = str(output_dir.resolve())
        accepted.append(row)
        seen_ids.add(airfoil.airfoil_id)
        seen_shapes.add(row["geometry_sha256"])

    for name, sections, source, provenance in candidates:
        if source.startswith("ERROR:"):
            rejected.append({"name": name, "source": source, "reason": source.split(":", 2)[-1]})
            continue
        try:
            airfoil = screen_airfoil(name, sections, source, airfoil_cfg)
            if airfoil.airfoil_id in seen_ids:
                if provenance.get("source_file"):
                    raise ValueError(f"Duplicate pinned airfoil ID {airfoil.airfoil_id}")
                continue
            persist(airfoil, provenance)
            parents.append(airfoil)
        except (ValueError, OSError, IndexError, KeyError, np.linalg.LinAlgError) as exc:
            rejected.append({"name": name, "source": source, "reason": repr(exc)})
            if provenance.get("source_file"):
                rejections_path.write_text(json.dumps(rejected, indent=2, sort_keys=True), encoding="utf-8")
                raise RuntimeError(f"Pinned geometry rejected: {source}: {exc}") from exc

    augmentation = airfoil_cfg.get("augmentation", {})
    count = int(augmentation.get("count_per_parent", 0))
    fraction = float(augmentation.get("fraction_of_parents", 1.0))
    sigma = float(augmentation.get("weight_sigma", 0.01))
    attempts = int(augmentation.get("max_attempts_per_parent", max(30, count * 30)))
    max_displacement = float(augmentation.get("max_displacement_over_c", 0.015))
    if (count < 0 or not 0 <= fraction <= 1 or not np.isfinite(sigma) or sigma <= 0
            or not np.isfinite(max_displacement) or max_displacement <= 0):
        raise ValueError("Invalid CST augmentation count, fraction, sigma or displacement")
    if count and attempts < count:
        raise ValueError("max_attempts_per_parent must be at least count_per_parent")
    seed = int(cfg["project"]["random_seed"])
    chosen_parents = sorted(parents, key=lambda p: (seeded_key(seed, p.airfoil_id), p.airfoil_id))
    chosen_parents = chosen_parents[:int(np.ceil(fraction * len(chosen_parents)))] if count else []
    for parent in chosen_parents:
        parent_seed = seeded_key(seed, f"augmentation|{parent.airfoil_id}")
        rng = np.random.default_rng(parent_seed)
        generated = 0
        for attempt in range(attempts):
            name = f"{parent.name}_aug_{attempt:03d}"
            source = f"cst_augmentation:{parent.airfoil_id}"
            params = perturbed_cst(parent.cst, rng, sigma)
            try:
                airfoil = screen_airfoil(
                    name, sections_from_cst(params, int(airfoil_cfg["points_per_side"])),
                    source, airfoil_cfg,
                )
                displacement = float(np.max(np.abs(airfoil.contour[:, 1] - parent.contour[:, 1])))
                if displacement > max_displacement:
                    raise ValueError(f"Maximum ordinate displacement {displacement} exceeds limit")
                if geometry_digest(airfoil.contour) in seen_shapes:
                    raise ValueError("Augmentation duplicates an existing normalized shape")
                persist(airfoil, {"kind": "cst_perturbation", "seed": parent_seed,
                                 "random_generator": "numpy.PCG64",
                                 "attempt": attempt, "weight_sigma": sigma,
                                 "proposed_cst_vector": params.vector().tolist(),
                                 "max_ordinate_displacement_over_c": displacement,
                                 "parent_geometry_sha256": geometry_digest(parent.contour)},
                        parent_id=parent.airfoil_id)
                generated += 1
                if generated >= count:
                    break
            except (ValueError, OSError, np.linalg.LinAlgError) as exc:
                rejected.append({"name": name, "source": source, "reason": repr(exc)})
        if generated < count:
            rejected.append({"name": parent.name, "source": f"cst_augmentation:{parent.airfoil_id}",
                             "reason": f"Only {generated}/{count} variants passed after {attempts} attempts"})

    rejections_path.write_text(
        json.dumps(rejected, indent=2, sort_keys=True), encoding="utf-8"
    )
    if not accepted:
        raise RuntimeError("All candidate airfoils were rejected; inspect preparation_rejections.json")
    expected = airfoil_cfg.get("expected_geometries")
    if expected is not None and len(accepted) != expected:
        raise RuntimeError(f"Expected {expected} geometries, prepared {len(accepted)}. "
                           "Inspect preparation_rejections.json before generating cases.")

    index_path = paths["manifests"] / "airfoils.csv"
    flat_rows = []
    for row in accepted:
        flat_rows.append(
            {
                "airfoil_id": row["airfoil_id"],
                "name": row["name"],
                "source": row["source"],
                "geometry_sha256": row["geometry_sha256"],
                "parent_airfoil_id": row.get("parent_airfoil_id", ""),
                "directory": row["directory"],
                "cst_fit_rmse_y_over_c": row["cst_fit_rmse_y_over_c"],
                "max_thickness_over_c": row["max_thickness_over_c"],
                "max_thickness_x_over_c": row["max_thickness_x_over_c"],
                "max_abs_camber_over_c": row["max_abs_camber_over_c"],
            }
        )
    pd.DataFrame(flat_rows).to_csv(index_path, index=False)
    return index_path
