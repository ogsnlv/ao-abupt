from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import qmc

from .config import ensure_project_dirs
from .geometry_catalog import geometry_digest, geometry_groups, seeded_key
from .physics import state_from_re_ma, sutherland_dynamic_viscosity


def _scale_unit(values: np.ndarray, bounds: list[float], mode: str = "linear") -> np.ndarray:
    lower, upper = map(float, bounds)
    if mode == "linear":
        return lower + values * (upper - lower)
    if mode == "log":
        return 10.0 ** (np.log10(lower) + values * (np.log10(upper) - np.log10(lower)))
    raise ValueError(f"Unknown scaling mode: {mode}")


def split_for_airfoil(airfoil_id: str, split_cfg: dict[str, float]) -> str:
    value = int(hashlib.sha256(airfoil_id.encode()).hexdigest()[:16], 16) / float(16**16)
    train_cut = float(split_cfg["train"])
    val_cut = train_cut + float(split_cfg["validation"])
    if value < train_cut:
        return "train"
    if value < val_cut:
        return "validation"
    return "test"


def _case_id(airfoil_id: str, state: dict[str, Any]) -> str:
    payload = (
        f"{airfoil_id}|{state['reynolds']:.9e}|{state['mach']:.9f}|"
        f"{state['alpha_deg']:.9f}|{state['turbulence_intensity']:.9e}"
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:20]


def generate_manifest(cfg: dict[str, Any]) -> Path:
    paths = ensure_project_dirs(cfg)
    airfoil_root = paths["airfoils"]
    index_path = paths["manifests"] / "airfoils.csv"
    if index_path.exists():
        airfoil_ids = pd.read_csv(index_path)["airfoil_id"].astype(str).tolist()
        metadata_files = [airfoil_root / airfoil_id / "metadata.json" for airfoil_id in sorted(airfoil_ids)]
    else:
        metadata_files = sorted(airfoil_root.glob("*/metadata.json"))
    if not metadata_files:
        raise FileNotFoundError(
            f"No prepared airfoils found in {airfoil_root}. Run prepare_airfoils first."
        )

    sampling = cfg["sampling"]
    thermo = sampling["thermodynamic_state"]
    n_cases = int(sampling["cases_per_airfoil"])
    seed0 = int(cfg["project"]["random_seed"])
    # Fixed atmosphere: Re alone sets speed, so Mach is derived passive metadata.
    mode = "fixed_atmosphere_re_to_mach"
    temperature = float(thermo["temperature_K"])
    gas_constant = float(thermo["gas_constant_J_kgK"])
    density = float(thermo["pressure_Pa"]) / (gas_constant * temperature)
    sound_speed = np.sqrt(float(thermo["gamma"]) * gas_constant * temperature)
    mu = sutherland_dynamic_viscosity(temperature, float(thermo["sutherland_As"]),
                                      float(thermo["sutherland_Ts_K"]))
    mach_per_re = mu / (density * float(thermo["chord_m"]) * sound_speed)
    derived_mach = np.asarray(sampling["reynolds"], dtype=float) * mach_per_re
    if derived_mach[0] < sampling["mach"][0] or derived_mach[1] > sampling["mach"][1]:
        raise ValueError(
            f"At fixed atmosphere the full Re interval requires Mach {derived_mach.tolist()}, "
            "outside sampling.mach; adjust the configured Re or Mach bounds."
        )

    metadata_rows = [json.loads(path.read_text(encoding="utf-8")) for path in metadata_files]
    contours = []
    expected = cfg["airfoils"].get("expected_geometries")
    if expected is not None and len(metadata_files) != expected:
        raise ValueError(f"Expected {expected} geometries, found {len(metadata_files)}")
    for path, row in zip(metadata_files, metadata_rows):
        with np.load(path.parent / "geometry.npz") as archive:
            contours.append(archive["contour"].copy())
        if path.parent.name != row["airfoil_id"] or geometry_digest(contours[-1]) != row["geometry_sha256"]:
            raise ValueError(f"Prepared geometry does not match metadata: {path}")
    groups, group_report = geometry_groups(
        metadata_rows, contours,
        tolerance=float(sampling.get("near_duplicate_tolerance_over_c", 0.001)),
    )

    families = {row["airfoil_id"]: row["family_group"] for row in metadata_rows if row.get("family_group")}
    rows: list[dict[str, Any]] = []
    for metadata_path, metadata in zip(metadata_files, metadata_rows):
        airfoil_id = metadata["airfoil_id"]
        group_id = groups[airfoil_id]
        split = split_for_airfoil(group_id, sampling["split_by_airfoil"])

        # Scramble independently per geometry; columns are Re, alpha and Tu.
        sampler = qmc.Sobol(d=3, scramble=True, seed=seeded_key(seed0, airfoil_id))
        batch_power = max(4, int(np.ceil(np.log2(max(n_cases * 2, 16)))))
        unit = sampler.random_base2(m=batch_power)[:n_cases]
        re_values = _scale_unit(unit[:, 0], sampling["reynolds"], sampling["reynolds_scale"])
        alpha_values = _scale_unit(unit[:, 1], sampling["alpha_deg"], "linear")
        tu_values = _scale_unit(unit[:, 2], sampling["turbulence_intensity"], sampling["turbulence_scale"])
        for condition_index, (re, alpha, tu) in enumerate(zip(re_values, alpha_values, tu_values)):
            state = state_from_re_ma(
                reynolds=float(re),
                mach=float(re * mach_per_re),
                alpha_deg=float(alpha),
                turbulence_intensity=float(tu),
                turbulent_length_scale_over_c=float(sampling["turbulent_length_scale_over_c"]),
                chord_m=float(thermo["chord_m"]),
                temperature_K=temperature,
                gamma=float(thermo["gamma"]),
                gas_constant_J_kgK=gas_constant,
                sutherland_As=float(thermo["sutherland_As"]),
                sutherland_Ts_K=float(thermo["sutherland_Ts_K"]),
            )
            state_dict = state.as_dict()
            row: dict[str, Any] = {
                "case_id": _case_id(airfoil_id, state_dict),
                "airfoil_id": airfoil_id,
                "airfoil_name": metadata["name"],
                "airfoil_dir": str(metadata_path.parent.resolve()),
                "split": split,
                "geometry_group": group_id,
                "geometry_sha256": metadata["geometry_sha256"],
                "sampling_mode": mode,
                "condition_index": condition_index,
                "status": "planned",
            }
            if families:
                row["family_group"] = families.get(metadata.get("parent_airfoil_id", airfoil_id), "")
            for key, value in state_dict.items():
                if isinstance(value, (tuple, list)):
                    for i, component in enumerate(value):
                        row[f"{key}_{i}"] = component
                else:
                    row[key] = value
            rows.append(row)

    frame = pd.DataFrame(rows)
    manifest_path = paths["manifests"] / "cases.csv"
    if manifest_path.exists():
        previous = pd.read_csv(manifest_path, keep_default_na=False, dtype={"case_id": str, "family_group": str})
        immutable = [column for column in frame.columns if column not in {"status", "airfoil_dir"}]
        # Preserve solver progress on an identical replay. A changed design needs
        # its own project root so labels and split assignments cannot be mixed.
        if set(immutable).issubset(previous.columns) and len(previous) == len(frame):
            try:
                pd.testing.assert_frame_equal(
                    previous[immutable].sort_values("case_id").reset_index(drop=True),
                    frame[immutable].sort_values("case_id").reset_index(drop=True),
                    check_dtype=False, check_exact=False, rtol=1e-10, atol=1e-12,
                )
            except AssertionError:
                pass
            else:
                return manifest_path
        raise FileExistsError(
            f"Existing manifest differs: {manifest_path}. Use a new project.root to preserve "
            "existing cases, progress and split assignments."
        )
    frame.to_csv(manifest_path, index=False)
    summary = {
        "airfoils": len(metadata_files),
        "cases": len(frame),
        "sampling_mode": mode,
        "random_seed": seed0,
        "sobol_seed_method": "sha256(project_seed|airfoil_id)_first_32_bits",
        "geometry_groups": len(group_report["groups"]),
        "split_counts": frame.groupby("split").size().to_dict(),
        "split_geometry_counts": frame.groupby("split").airfoil_id.nunique().to_dict(),
        "split_group_counts": frame.groupby("split").geometry_group.nunique().to_dict(),
        "reynolds_range": [float(frame.reynolds.min()), float(frame.reynolds.max())],
        "mach_range": [float(frame.mach.min()), float(frame.mach.max())],
        "alpha_range_deg": [float(frame.alpha_deg.min()), float(frame.alpha_deg.max())],
        "pressure_range_Pa": [float(frame.pressure_Pa.min()), float(frame.pressure_Pa.max())],
    }
    group_report["split_assignments"] = {
        group: split_for_airfoil(group, sampling["split_by_airfoil"])
        for group in group_report["groups"]
    }
    (paths["manifests"] / "geometry_groups.json").write_text(
        json.dumps(group_report, indent=2, sort_keys=True), encoding="utf-8"
    )
    (paths["manifests"] / "cases_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    return manifest_path
