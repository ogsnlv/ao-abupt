from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import ensure_project_dirs

FLOW_CONVENTION = "positive_alpha_positive_z_v1"


@dataclass
class RunningStats:
    count: int = 0
    mean: np.ndarray | None = None
    m2: np.ndarray | None = None

    def update(self, values: np.ndarray) -> None:
        values = np.asarray(values, dtype=np.float64)
        if values.ndim == 1:
            values = values[:, None]
        if not np.all(np.isfinite(values)):
            raise ValueError("Nonfinite values must be rejected before dataset normalization")
        if len(values) == 0:
            return
        batch_count = len(values)
        batch_mean = np.mean(values, axis=0)
        batch_m2 = np.sum((values - batch_mean) ** 2, axis=0)
        if self.count == 0:
            self.count = batch_count
            self.mean = batch_mean
            self.m2 = batch_m2
            return
        assert self.mean is not None and self.m2 is not None
        delta = batch_mean - self.mean
        total = self.count + batch_count
        self.mean = self.mean + delta * batch_count / total
        self.m2 = self.m2 + batch_m2 + delta**2 * self.count * batch_count / total
        self.count = total

    def result(self) -> dict[str, Any]:
        if self.count == 0 or self.mean is None or self.m2 is None:
            raise ValueError("No values accumulated")
        variance = self.m2 / max(self.count - 1, 1)
        std = np.sqrt(np.maximum(variance, 1e-20))
        return {"count": self.count, "mean": self.mean.tolist(), "std": std.tolist()}


def pack_dataset(cfg: dict[str, Any]) -> Path:
    paths = ensure_project_dirs(cfg)
    manifest_path = paths["manifests"] / "cases.csv"
    frame = pd.read_csv(manifest_path)
    frame = frame[frame["status"] == "extracted"].copy()
    if frame.empty:
        raise ValueError("No extracted cases are available")
    if frame["case_id"].duplicated().any():
        raise ValueError("Duplicate case IDs in extracted manifest")
    if frame.groupby("airfoil_id")["split"].nunique().max() > 1:
        raise ValueError("Geometry leakage across dataset splits")
    if "geometry_group" in frame and frame.groupby("geometry_group")["split"].nunique().max() > 1:
        raise ValueError("Related geometry groups leak across dataset splits")
    if not (frame["split"] == "train").any():
        raise ValueError("At least one training geometry is required for normalization")
    sample_hashes = []
    family = cfg["solver"]["family"]
    incompressible = family == "incompressible_steady_rans"
    conventions = {
        "solver_family": family,
        "turbulence_model": cfg["solver"]["turbulence_model"],
        "pressure_convention": "kinematic_gauge" if incompressible else "absolute_Pa",
        "wall_shear_convention": "kinematic_m2_s2" if incompressible else "dynamic_Pa",
    }
    for _, row in frame.iterrows():
        path_string = row["result_path"]
        path = Path(path_string)
        with np.load(path, allow_pickle=False) as sample:
            if "flow_convention" not in sample or str(sample["flow_convention"].item()) != FLOW_CONVENTION:
                raise ValueError(f"Unmarked or incompatible flow convention: {path}")
            for key, expected in conventions.items():
                if key not in sample or sample[key].shape != () or str(sample[key].item()) != expected:
                    raise ValueError(f"Unmarked or incompatible {key}: {path}; expected {expected}")
            if "qc_passed" not in sample or sample["qc_passed"].dtype.kind != "b" or sample["qc_passed"].shape != () or sample["qc_passed"].item() is not True:
                raise ValueError(f"Sample does not have passing extraction QC: {path}")
            for name in sample.files:
                if np.issubdtype(sample[name].dtype, np.number) and not np.isfinite(sample[name]).all():
                    raise ValueError(f"Nonfinite {name}: {path}")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        recorded = row.get("result_sha256")
        if isinstance(recorded, str) and recorded and recorded != digest:
            raise ValueError(f"Extracted sample changed since verification: {path}")
        sample_hashes.append(digest)
    frame["result_sha256"] = sample_hashes

    index_columns = [
        "case_id",
        "airfoil_id",
        "airfoil_name",
        "split",
        "geometry_group",
        "parent_airfoil_id",
        "result_path",
        "result_sha256",
        "reynolds",
        "mach",
        "alpha_deg",
        "turbulence_intensity",
        "cl",
        "cd",
        "cm",
    ]
    index_columns = [column for column in index_columns if column in frame.columns]
    index_path = paths["dataset"] / "index.csv"
    index_frame = frame[index_columns].copy()
    index_frame["result_path"] = [os.path.relpath(p, paths["dataset"]) for p in frame["result_path"]]

    stats = {
        "condition": RunningStats(),
        "cst_vector": RunningStats(),
        "surface_cp": RunningStats(),
        "surface_ctau": RunningStats(),
        "volume_cp": RunningStats(),
        "volume_velocity": RunningStats(),
        "volume_vorticity": RunningStats(),
        "coefficients": RunningStats(),
    }
    train = frame[frame["split"] == "train"]
    cst_min: np.ndarray | None = None
    cst_max: np.ndarray | None = None
    for result_path in train["result_path"]:
        with np.load(result_path) as sample:
            stats["condition"].update(sample["condition"][None, :])
            stats["cst_vector"].update(sample["cst_vector"][None, :])
            current_cst = sample["cst_vector"].astype(np.float64)
            cst_min = current_cst.copy() if cst_min is None else np.minimum(cst_min, current_cst)
            cst_max = current_cst.copy() if cst_max is None else np.maximum(cst_max, current_cst)
            stats["surface_cp"].update(sample["surface_cp"])
            stats["surface_ctau"].update(sample["surface_ctau"])
            stats["volume_cp"].update(sample["volume_cp"])
            stats["volume_velocity"].update(sample["volume_velocity"])
            stats["volume_vorticity"].update(sample["volume_vorticity"])
            stats["coefficients"].update(sample["coefficients"][None, :])

    normalization = {name: accumulator.result() for name, accumulator in stats.items()}
    if cst_min is not None and cst_max is not None:
        normalization["cst_vector"]["min"] = cst_min.tolist()
        normalization["cst_vector"]["max"] = cst_max.tolist()
    (paths["dataset"] / "normalization.json").write_text(
        json.dumps(normalization, indent=2, sort_keys=True), encoding="utf-8"
    )

    schema = {
        "version": 2,
        **conventions,
        "mach_interpretation": (
            "Passive atmosphere-derived metadata; solver has no compressibility physics"
            if incompressible else "Compressible solver condition"
        ),
        "flow_convention": FLOW_CONVENTION,
        "normalization_fit_split": "train",
        "sample_counts": frame["split"].value_counts().to_dict(),
        "geometry_counts": frame.groupby("split")["airfoil_id"].nunique().to_dict(),
        "coordinate_system": {
            "model_2d_coordinates": ["x_over_c", "z_over_c"],
            "openfoam_axes": ["x", "spanwise_y", "z"],
            "vorticity_component": "omega_y * c / U_inf",
        },
        "condition": [
            "log10_reynolds",
            "mach",
            "sin_alpha",
            "cos_alpha",
            "log10_turbulence_intensity",
        ],
        "cst_vector": "upper_weights[8], lower_weights[8], leading_edge_weight, te_thickness",
        "surface_targets": ["cp", "ctau_x", "ctau_z"],
        "volume_targets": ["cp", "u_x/U_inf", "u_z/U_inf", "omega_y*c/U_inf"],
        "coefficients": ["cl", "cd", "cm_c_over_4"],
        "split_policy": "all conditions for an airfoil belong to the same split",
        "anchor_query_policy": {
            "geometry": "canonical CST contour",
            "surface_anchors": "CST segment midpoints; no anchor loss",
            "volume_anchors": "mesh-independent near-body/wake/global samples; no anchor loss",
            "queries": "OpenFOAM mesh positions carrying supervised targets",
        },
        "notes": [
            "Normals and integration weights are derived from actual CFD boundary faces.",
            "surface_ctau represents body traction, checked against forceCoeffs.",
            "Coordinates and field outputs are mesh-independent point clouds.",
        ],
    }
    (paths["dataset"] / "schema.json").write_text(
        json.dumps(schema, indent=2, sort_keys=True), encoding="utf-8"
    )
    # Publish the index last: its presence means normalization and schema exist.
    index_frame.to_csv(index_path.with_suffix(".csv.tmp"), index=False)
    index_path.with_suffix(".csv.tmp").replace(index_path)
    return index_path
