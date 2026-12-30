from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import ensure_project_dirs
from .geometry_catalog import geometry_digest, sha256_file
from .physics import FLOW_CONVENTION, solver_family_metadata

NORMALIZED_ARRAYS = ("condition", "cst_vector", "surface_cp", "surface_ctau", "volume_cp",
                     "volume_velocity", "volume_vorticity", "coefficients")


DATASET_VERSION = 3
IDENTITY_COLUMNS = ("case_id", "airfoil_id", "geometry_group", "geometry_sha256", "split")
CONDITION_COLUMNS = ("reynolds", "mach", "alpha_deg", "turbulence_intensity")
COEFFICIENT_COLUMNS = ("cl", "cd", "cm")
INDEX_DTYPES = dict.fromkeys((*IDENTITY_COLUMNS, "result_sha256", "family_group"), str)


def read_index(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=INDEX_DTYPES, keep_default_na=False, float_precision="round_trip")


def validate_index(frame: pd.DataFrame, *, all_splits: bool) -> None:
    required = {*IDENTITY_COLUMNS, *CONDITION_COLUMNS, *COEFFICIENT_COLUMNS, "result_path", "result_sha256"}
    missing = required - set(frame)
    if missing:
        raise ValueError(f"Dataset index is missing columns: {sorted(missing)}")
    for key in (*IDENTITY_COLUMNS, "result_path", "result_sha256"):
        if frame[key].isna().any() or frame[key].astype(str).str.strip().eq("").any():
            raise ValueError(f"Missing or blank dataset {key}")
    for key in ("result_sha256", "geometry_sha256"):
        if not frame[key].str.fullmatch(r"[0-9a-f]{64}").all():
            raise ValueError(f"Invalid {key} in dataset index")
    if frame.case_id.duplicated().any():
        raise ValueError("Dataset contains duplicate case IDs")
    if frame.result_path.duplicated().any() or frame.result_sha256.duplicated().any():
        raise ValueError("Duplicate sample content or result path in dataset")
    expected = {"train", "validation", "test"}
    if (not set(frame.split).issubset(expected) or "train" not in set(frame.split)
            or (all_splits and set(frame.split) != expected)):
        raise ValueError("Nonempty train, validation and test splits are required" if all_splits
                         else "A training split and recognized split names are required")
    for key in ("airfoil_id", "geometry_group", "geometry_sha256", "family_group"):
        if key in frame and (frame.loc[frame[key] != ""].groupby(key).split.nunique() > 1).any():
            raise ValueError(f"Geometry leakage: {key} occurs in multiple splits")
    if ((frame.groupby("airfoil_id")[["geometry_group", "geometry_sha256"]].nunique() > 1).any().any()
            or (frame.groupby("geometry_sha256").geometry_group.nunique() > 1).any()):
        raise ValueError("Inconsistent geometry identity, digest or group")
    if frame.duplicated(["geometry_sha256", *CONDITION_COLUMNS]).any():
        raise ValueError("Duplicate geometry and operating condition in dataset")


def physical_condition(row: dict) -> np.ndarray:
    values = np.asarray([row[key] for key in CONDITION_COLUMNS], dtype=np.float64)
    if not np.isfinite(values).all() or np.any(values[[0, 1, 3]] <= 0):
        raise ValueError("Physical condition must have finite values and positive Re, Mach and Tu")
    return values


def verify_sample_identity(sample, row: dict, *, check_qc: bool = True) -> None:
    """Check the embedded sample against the manifest before accepting or using it."""
    for key in IDENTITY_COLUMNS:
        if (key not in sample or sample[key].shape != () or sample[key].dtype.kind != "U"
                or not sample[key].item().strip() or sample[key].item() != row[key]):
            raise ValueError(f"Sample identity mismatch for {key}: {row['case_id']}")
    if (sample["geometry_xy"].ndim != 2 or sample["geometry_xy"].shape[1] != 2
            or not np.isfinite(sample["geometry_xy"]).all()
            or geometry_digest(sample["geometry_xy"]) != row["geometry_sha256"]):
        raise ValueError(f"Sample geometry digest mismatch: {row['case_id']}")
    physical = physical_condition(row)
    re, mach, alpha, tu = physical
    angle = np.deg2rad(alpha)
    condition = np.array([np.log10(re), mach, np.sin(angle), np.cos(angle), np.log10(tu)], dtype=np.float32)
    if ("physical_condition" not in sample or sample["physical_condition"].shape != (4,)
            or not np.allclose(sample["physical_condition"], physical, rtol=1e-12, atol=1e-14)
            or sample["condition"].shape != (5,)
            or not np.allclose(sample["condition"], condition, rtol=1e-7, atol=1e-9)):
        raise ValueError(f"Sample condition disagrees with index: {row['case_id']}")
    if check_qc and ("qc_passed" not in sample or sample["qc_passed"].shape != () or
                     sample["qc_passed"].dtype.kind != "b" or sample["qc_passed"].item() is not True):
        raise ValueError(f"Sample lacks accepted extraction QC: {row['case_id']}")
    if ("flow_convention" not in sample or sample["flow_convention"].shape != ()
            or sample["flow_convention"].item() != FLOW_CONVENTION):
        raise ValueError(f"Incompatible sample flow convention: {row['case_id']}")
    if all(key in row for key in COEFFICIENT_COLUMNS):
        coefficients = np.array([row[key] for key in COEFFICIENT_COLUMNS], dtype=np.float32)
        if (sample["coefficients"].shape != (3,) or not np.isfinite(coefficients).all()
                or coefficients[1] <= 0 or not np.allclose(sample["coefficients"], coefficients,
                                                           rtol=1e-7, atol=1e-10)):
            raise ValueError(f"Invalid or inconsistent sample coefficients: {row['case_id']}")


def validate_sample_fidelity(sample, fidelity: dict) -> None:
    for key in ("solver_family", "turbulence_model", "pressure_convention", "wall_shear_convention"):
        if key not in sample or sample[key].shape != () or sample[key].item() != fidelity[key]:
            raise ValueError(f"Incompatible sample {key}; expected {fidelity[key]}")


def surface_layout(contour: np.ndarray, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Classify against the meshed polyline, then walk upper TE to LE to lower TE."""
    if (contour.ndim != 2 or contour.shape[1] != 2 or len(contour) < 3 or len(contour) % 2 != 1
            or xy.ndim != 2 or xy.shape[1] != 2 or not np.isfinite(xy).all()):
        raise ValueError("Invalid surface or contour coordinates")
    mid = len(contour) // 2
    upper, lower = contour[mid::-1], contour[mid:]
    if np.any(np.diff(upper[:, 0]) <= 0) or np.any(np.diff(lower[:, 0]) <= 0):
        raise ValueError("Each surface of the canonical contour must be single-valued in x")
    # The first chord segment is straight. Near a cambered nose, the analytic
    # CST midline can sit outside that segment and assign a face to the wrong side.
    x, z = xy.T
    camber = .5 * (np.interp(x, *upper.T) + np.interp(x, *lower.T))
    is_upper = z >= camber
    if not is_upper.any() or is_upper.all():
        raise ValueError("Surface must contain both upper and lower faces")
    # Many faces can map to the same canonical vertex. Sort by actual position
    # on each branch so VTK cell order cannot break the contour traversal.
    order = np.lexsort((z, np.where(is_upper, -x, x), ~is_upper))
    return is_upper, order


def verify_file(path: Path, row: dict, fidelity: dict) -> None:
    """Validate against the original extraction digest. Never create a missing receipt."""
    if sha256_file(path) != row["result_sha256"]:
        raise ValueError(f"Dataset sample checksum mismatch: {path}")
    with np.load(path, allow_pickle=False) as archive:
        sample = {key: archive[key] for key in archive.files}
    validate_sample_fidelity(sample, fidelity)
    verify_sample_identity(sample, row)
    for name in (*NORMALIZED_ARRAYS, "surface_xy", "surface_normal", "surface_ds_over_c", "volume_xy"):
        if name not in sample or not sample[name].size or not np.isfinite(sample[name]).all():
            raise ValueError(f"Missing, empty or nonfinite {name}: {path}")
    if sample["cst_vector"].ndim != 1:
        raise ValueError(f"CST parameters must be a vector: {path}")
    for prefix, channels in (
        ("surface", {"xy": 2, "normal": 2, "ds_over_c": 1, "cp": 1, "ctau": 2}),
        ("volume", {"xy": 2, "cp": 1, "velocity": 2, "vorticity": 1}),
    ):
        count = sample[f"{prefix}_xy"].shape[0]
        for suffix, width in channels.items():
            name = f"{prefix}_{suffix}"
            if sample[name].shape != ((count, width) if width > 1 else (count,)):
                raise ValueError(f"Point/label shape mismatch in {name}: {path}")
    if np.any(sample["surface_ds_over_c"] <= 0):
        raise ValueError(f"Surface integration weights must be positive: {path}")
    if "surface_is_upper" in sample:
        flags = sample["surface_is_upper"]
        upper, order = surface_layout(sample["geometry_xy"], sample["surface_xy"])
        if (flags.dtype.kind not in "bui" or not np.array_equal(flags, upper)
                or not np.all(np.where(upper, 1, -1) * sample["surface_normal"][:, 1] > 0)):
            raise ValueError(f"Surface side labels or normals disagree with the contour: {path}")
        if not np.array_equal(order, np.arange(len(order))):
            raise ValueError(f"Surface faces are out of contour order: {path}")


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


def train_normalization(result_paths) -> dict[str, Any]:
    """Train-split moments shared by dataset packing and model training."""
    stats = {name: RunningStats() for name in NORMALIZED_ARRAYS}
    cst_min: np.ndarray | None = None
    cst_max: np.ndarray | None = None
    for path in result_paths:
        with np.load(path, allow_pickle=False) as sample:
            for name in NORMALIZED_ARRAYS:
                value = sample[name]
                stats[name].update(value[None, :] if name in {"condition", "cst_vector", "coefficients"} else value)
            cst = sample["cst_vector"].astype(np.float64)
            cst_min = cst.copy() if cst_min is None else np.minimum(cst_min, cst)
            cst_max = cst.copy() if cst_max is None else np.maximum(cst_max, cst)
    normalization = {name: accumulator.result() for name, accumulator in stats.items()}
    for values in normalization.values():
        values["std"] = np.maximum(values["std"], 1e-6).tolist()
    normalization["cst_vector"].update(min=cst_min.tolist(), max=cst_max.tolist())
    return normalization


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


def training_support(frame: pd.DataFrame, binning: dict, options: dict) -> dict:
    """Count distinct operating states per shape and populated joint training bins."""
    splits = ("train", "validation", "test")
    minimum = int(options.get("minimum_conditions_per_geometry", 1))
    requested_groups = options.get("minimum_supported_groups") or {}
    counts = (frame.drop_duplicates(["airfoil_id", *CONDITION_COLUMNS])
              .groupby(["split", "geometry_group", "airfoil_id"]).size())
    supported = counts[counts >= minimum].reset_index(name="conditions")
    groups = {split: int(supported.loc[supported.split == split, "geometry_group"].nunique())
              for split in splits}
    independent = {split: int(frame.loc[frame.split == split, "geometry_group"].nunique())
                   for split in splits}
    training = frame[frame.split == "train"]
    indices = []
    total = 1
    for name in binning["bin_order"]:
        edges = np.asarray(binning["axes"][name]["edges"], dtype=float)
        values = training[name].to_numpy(dtype=float)
        if not np.isfinite(values).all() or np.any(values < edges[0]) or np.any(values > edges[-1]):
            raise ValueError(f"Training {name} lies outside predeclared coverage bounds")
        indices.append(np.minimum(np.searchsorted(edges, values, side="right") - 1, len(edges) - 2))
        total *= len(edges) - 1
    occupied = len(set(zip(*indices)))
    fraction = occupied / total
    problems = []
    if len(frame) < int(options.get("minimum_samples_for_training", 0)):
        problems.append(f"Only {len(frame)} accepted samples; insufficient for configured training gate")
    if min(independent.values()) < int(options.get("minimum_geometries_per_split", 0)):
        problems.append(f"Too few independent geometries per split: {independent}")
    if fraction < float(options.get("minimum_train_bin_fraction", 0)):
        problems.append(f"Training occupies only {occupied}/{total} joint condition bins")
    for split, threshold in requested_groups.items():
        if groups[split] < threshold:
            problems.append(f"{split} has {groups[split]}/{threshold} groups with a shape at {minimum} conditions")
    return {"passed": not problems, "reasons": problems, "accepted_samples": len(frame),
            "independent_groups": independent, "supported_groups": groups,
            "train_occupied_bins": occupied, "total_bins": total, "train_bin_fraction": fraction,
            "requirements": {key: options[key] for key in (
                "minimum_samples_for_training", "minimum_geometries_per_split", "minimum_train_bin_fraction",
                "minimum_conditions_per_geometry", "minimum_supported_groups") if key in options}}


def pack_dataset(cfg: dict[str, Any]) -> Path:
    paths = ensure_project_dirs(cfg)
    manifest_path = paths["manifests"] / "cases.csv"
    frame = read_index(manifest_path)
    frame = frame[frame["status"] == "extracted"].copy()
    if frame.empty:
        raise ValueError("No extracted cases are available")
    validate_index(frame, all_splits=False)
    family = cfg["solver"]["family"]
    conventions = {key: value for key, value in solver_family_metadata(family).items()
                   if key != "solver_executable"}
    conventions["turbulence_model"] = cfg["solver"]["turbulence_model"]
    for row in frame.to_dict("records"):
        verify_file(Path(row["result_path"]), row, conventions)

    index_columns = [
        "case_id",
        "airfoil_id",
        "airfoil_name",
        "split",
        "geometry_group",
        "geometry_sha256",
        "family_group",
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

    normalization = train_normalization(frame.loc[frame["split"] == "train", "result_path"])
    (paths["dataset"] / "normalization.json").write_text(
        json.dumps(normalization, indent=2, sort_keys=True), encoding="utf-8"
    )

    schema = {
        "version": DATASET_VERSION,
        "sample_identity": list(IDENTITY_COLUMNS),
        "physical_condition": list(CONDITION_COLUMNS),
        **conventions,
        "mach_interpretation": "Passive atmosphere-derived metadata; solver has no compressibility physics",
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
        "split_policy": "All conditions for a geometry hash, group and curated family share one split",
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
    if cfg.get("sampling"):
        schema["sampling"] = {key: cfg["sampling"][key] for key in (
            "thermodynamic_state", "reynolds", "mach", "alpha_deg", "turbulence_intensity",
            "turbulent_length_scale_over_c") if key in cfg["sampling"]}
    if cfg.get("airfoils"):
        schema["geometry"] = {key: cfg["airfoils"][key] for key in (
            "cst_weights_per_side", "cst_n1", "cst_n2", "points_per_side", "force_sharp_te",
            "min_thickness_over_c", "max_thickness_over_c", "max_abs_camber_over_c") if key in cfg["airfoils"]}
    if cfg.get("campaign") and cfg.get("sampling"):
        bins = coverage_binning(cfg)
        support = training_support(frame, bins, cfg["campaign"])
        schema["training_support"] = dict(support, binning=bins)
    (paths["dataset"] / "schema.json").write_text(
        json.dumps(schema, indent=2, sort_keys=True), encoding="utf-8"
    )
    # Publish the index last: its presence means normalization and schema exist.
    index_frame.to_csv(index_path.with_suffix(".csv.tmp"), index=False)
    index_path.with_suffix(".csv.tmp").replace(index_path)
    return index_path
