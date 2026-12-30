"""PyTorch dataset adapter for CAD-conditioned, mesh-independent AB-UPT training."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from ao_abupt.dataset import (
    DATASET_VERSION,
    read_index,
    validate_index,
    validate_sample_fidelity,
    verify_sample_identity,
)
from ao_abupt.geometry_catalog import seeded_key
from ao_abupt.physics import FLOW_CONVENTION, solver_family_metadata


def fidelity_from_schema(schema: dict) -> dict:
    family = schema.get("solver_family")
    try:
        metadata = solver_family_metadata(family)
    except ValueError as exc:
        raise ValueError("Dataset schema must declare a supported solver_family") from exc
    pressure, shear = metadata["pressure_convention"], metadata["wall_shear_convention"]
    if schema.get("pressure_convention") != pressure or schema.get("wall_shear_convention") != shear:
        raise ValueError("Dataset pressure/shear conventions disagree with solver_family")
    turbulence_model = schema.get("turbulence_model")
    if turbulence_model not in {"kOmegaSST", "kOmegaSSTLM"}:
        raise ValueError("Dataset schema must declare a supported turbulence_model")
    return {"solver_family": family, "pressure_convention": pressure,
            "turbulence_model": turbulence_model,
            "wall_shear_convention": shear,
            "mach_interpretation": "Passive atmosphere-derived metadata; solver has no compressibility physics"}


class ABUPTAirfoilDataset(Dataset):
    """Return AB-UPT inputs using geometry-derived anchors and CFD query labels.

    This follows the CAD-training arrangement in the AB-UPT paper:

    - geometry input: canonical CST contour;
    - surface anchors: points generated from that contour;
    - volume anchors: mesh-independent points sampled from fixed spatial boxes;
    - queries/labels: actual OpenFOAM surface and volume mesh positions.

    No anchor loss is required. Consequently, the same anchor construction can
    be used for a new CST geometry at inference time without creating a CFD mesh.

    The supplied AB-UPT implementation asserts batch size 1 for geometry
    supernode pooling. Use ``collate_single`` with a PyTorch DataLoader.
    """

    def __init__(
        self,
        dataset_dir: str | Path,
        split: str,
        geometry_supernodes: int = 128,
        surface_anchors: int = 256,
        surface_queries: int | None = None,
        volume_anchors: int = 4096,
        volume_queries: int = 8192,
        volume_box: tuple[float, float, float, float] = (-5.0, 12.0, -6.0, 6.0),
        coordinate_scale: float = 1.0,
        base_seed: int = 0,
        normalization: dict[str, Any] | None = None,
    ) -> None:
        self.dataset_dir = Path(dataset_dir)
        schema_path = self.dataset_dir / "schema.json"
        schema = json.loads(schema_path.read_text()) if schema_path.is_file() else {}
        if schema.get("flow_convention") != FLOW_CONVENTION:
            raise ValueError("Regenerate legacy datasets with the positive-alpha/positive-z flow convention")
        self.fidelity = fidelity_from_schema(schema)
        if schema.get("version") != DATASET_VERSION:
            raise ValueError("Unsupported dataset schema. Re-extract samples with embedded identities.")
        frame = read_index(self.dataset_dir / "index.csv")
        validate_index(frame, all_splits=False)
        self.frame = frame[frame["split"] == split].reset_index(drop=True)
        if self.frame.empty:
            raise ValueError(f"No samples for split {split!r}")
        self.normalization = normalization or json.loads(
            (self.dataset_dir / "normalization.json").read_text(encoding="utf-8")
        )
        self.geometry_supernodes = geometry_supernodes
        self.surface_anchors = surface_anchors
        self.surface_queries = surface_queries
        self.volume_anchors = volume_anchors
        self.volume_queries = volume_queries
        self.volume_box = tuple(map(float, volume_box))
        self.coordinate_scale = coordinate_scale
        self.base_seed = base_seed
        self.epoch = 0

    def __len__(self) -> int:
        return len(self.frame)

    def set_epoch(self, epoch: int) -> None:
        """Change query and volume-anchor sampling deterministically between epochs."""
        self.epoch = int(epoch)

    def _rng(self, index: int) -> np.random.Generator:
        case_id = str(self.frame.iloc[index]["case_id"])
        # Preserve the campaign's existing sampling sequence. Other valid
        # string IDs need a stable seed that also uses the end of the ID.
        if re.fullmatch(r"[0-9a-f]{20}", case_id):
            case_seed = int(case_id[:16], 16) % (2**32)
        else:
            case_seed = seeded_key(0, case_id)
        return np.random.default_rng(case_seed ^ self.base_seed ^ (self.epoch * 0x9E3779B1))

    def _normalize(self, name: str, values: np.ndarray) -> np.ndarray:
        info = self.normalization[name]
        mean = np.asarray(info["mean"], dtype=np.float32)
        std = np.asarray(info["std"], dtype=np.float32)
        values = np.asarray(values, dtype=np.float32)
        if values.ndim == 1 and len(mean) == 1:
            values = values[:, None]
        return (values - mean) / std

    @staticmethod
    def _query_indices(
        rng: np.random.Generator,
        n: int,
        count: int | None,
    ) -> tuple[np.ndarray, bool]:
        if count is None or count < 0 or count >= n:
            return np.arange(n, dtype=np.int64), True
        return rng.choice(n, size=count, replace=False), False

    def _surface_anchor_points(self, geometry_xy: np.ndarray) -> np.ndarray:
        # The canonical contour includes the same sharp TE at both ends. Segment
        # midpoints avoid a duplicated anchor and are the natural force-query
        # coordinates used during optimization.
        midpoints = 0.5 * (geometry_xy[:-1] + geometry_xy[1:])
        if self.surface_anchors >= len(midpoints):
            return midpoints
        indices = np.linspace(0, len(midpoints) - 1, self.surface_anchors, dtype=np.int64)
        return midpoints[indices]

    def _volume_anchor_points(self, rng: np.random.Generator) -> np.ndarray:
        """Sample mesh-independent anchors with near-body and wake emphasis."""
        xmin, xmax, zmin, zmax = self.volume_box
        n_near = int(0.50 * self.volume_anchors)
        n_wake = int(0.30 * self.volume_anchors)
        n_global = self.volume_anchors - n_near - n_wake

        near = np.column_stack(
            [
                rng.uniform(-0.5, 1.5, n_near),
                rng.uniform(-0.75, 0.75, n_near),
            ]
        )
        wake = np.column_stack(
            [
                rng.uniform(0.75, min(10.0, xmax), n_wake),
                rng.uniform(max(-2.0, zmin), min(2.0, zmax), n_wake),
            ]
        )
        global_points = np.column_stack(
            [rng.uniform(xmin, xmax, n_global), rng.uniform(zmin, zmax, n_global)]
        )
        return np.concatenate([near, wake, global_points], axis=0).astype(np.float32)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.frame.iloc[index]
        rng = self._rng(index)
        result_path = Path(row["result_path"])
        if not result_path.is_absolute():
            result_path = self.dataset_dir / result_path
        with np.load(result_path, allow_pickle=False) as sample:
            arrays = {key: sample[key] for key in sample.files}
        validate_sample_fidelity(arrays, self.fidelity)
        verify_sample_identity(arrays, row)
        geometry_xy = arrays["geometry_xy"].astype(np.float32)
        n_super = min(self.geometry_supernodes, len(geometry_xy))
        super_idx = np.linspace(0, len(geometry_xy) - 1, n_super, dtype=np.int64)
        surface_anchor_xy = self._surface_anchor_points(geometry_xy)
        volume_anchor_xy = self._volume_anchor_points(rng)

        sq, surface_full = self._query_indices(
            rng, len(arrays["surface_xy"]), self.surface_queries
        )
        vq, _ = self._query_indices(rng, len(arrays["volume_xy"]), self.volume_queries)

        condition_raw = arrays["condition"].astype(np.float32)
        condition = self._normalize("condition", condition_raw[None, :])
        surface_cp = self._normalize("surface_cp", arrays["surface_cp"])
        surface_ctau = self._normalize("surface_ctau", arrays["surface_ctau"])
        volume_cp = self._normalize("volume_cp", arrays["volume_cp"])
        volume_velocity = self._normalize("volume_velocity", arrays["volume_velocity"])
        volume_vorticity = self._normalize("volume_vorticity", arrays["volume_vorticity"])

        model_input = {
            "geometry_position": torch.from_numpy(geometry_xy * self.coordinate_scale).float(),
            "geometry_supernode_idx": torch.from_numpy(super_idx).long(),
            "geometry_batch_idx": None,
            "flow_condition": torch.from_numpy(condition).float(),
            "surface_anchor_position": torch.from_numpy(
                surface_anchor_xy[None, ...] * self.coordinate_scale
            ).float(),
            "volume_anchor_position": torch.from_numpy(
                volume_anchor_xy[None, ...] * self.coordinate_scale
            ).float(),
            "surface_query_position": torch.from_numpy(
                arrays["surface_xy"][sq][None, ...] * self.coordinate_scale
            ).float(),
            "volume_query_position": torch.from_numpy(
                arrays["volume_xy"][vq][None, ...] * self.coordinate_scale
            ).float(),
        }
        # In CAD-conditioned training, anchors have no CFD labels. The loss is
        # calculated only at query positions from the OpenFOAM meshes.
        target = {
            "surface_query_pressure": torch.from_numpy(surface_cp[sq]).float(),
            "surface_query_wallshearstress": torch.from_numpy(surface_ctau[sq]).float(),
            "volume_query_pressure": torch.from_numpy(volume_cp[vq]).float(),
            "volume_query_velocity": torch.from_numpy(volume_velocity[vq]).float(),
            "volume_query_vorticity": torch.from_numpy(volume_vorticity[vq]).float(),
        }
        auxiliary = {
            "case_id": str(row["case_id"]),
            "cst_vector": torch.from_numpy(arrays["cst_vector"]).float(),
            "condition_raw": torch.from_numpy(condition_raw).float(),
            "coefficients": torch.from_numpy(arrays["coefficients"]).float(),
            "surface_full_coverage": surface_full,
            "surface_query_normal": torch.from_numpy(arrays["surface_normal"][sq]).float(),
            "surface_query_ds_over_c": torch.from_numpy(arrays["surface_ds_over_c"][sq]).float(),
        }
        return {"model_input": model_input, "target": target, "auxiliary": auxiliary}

    def denormalize(self, name: str, tensor: torch.Tensor) -> torch.Tensor:
        info = self.normalization[name]
        mean = torch.as_tensor(info["mean"], dtype=tensor.dtype, device=tensor.device)
        std = torch.as_tensor(info["std"], dtype=tensor.dtype, device=tensor.device)
        return tensor * std + mean


def collate_single(batch: list[dict[str, Any]]) -> dict[str, Any]:
    if len(batch) != 1:
        raise ValueError("The supplied AB-UPT geometry encoder currently supports batch size 1")
    return batch[0]


def integrate_surface_coefficients(
    cp: torch.Tensor,
    ctau: torch.Tensor,
    normal: torch.Tensor,
    ds_over_c: torch.Tensor,
    condition_raw: torch.Tensor,
) -> torch.Tensor:
    """Return [Cl, Cd] from body-outward normals and body traction targets."""
    force = torch.sum((-cp * normal + ctau) * ds_over_c[:, None], dim=0)
    sin_alpha = condition_raw[2]
    cos_alpha = condition_raw[3]
    drag_dir = torch.stack([cos_alpha, sin_alpha])
    lift_dir = torch.stack([-sin_alpha, cos_alpha])
    cd = torch.dot(force, drag_dir)
    cl = torch.dot(force, lift_dir)
    return torch.stack([cl, cd])


def integrate_pitching_moment(cp: torch.Tensor, ctau: torch.Tensor, normal: torch.Tensor,
                              ds_over_c: torch.Tensor, surface_xy: torch.Tensor) -> torch.Tensor:
    """Return positive-y Cm about the quarter chord for unscaled x/c and z/c."""
    force = (-cp * normal + ctau) * ds_over_c[:, None]
    return (surface_xy[:, 1] * force[:, 0] - (surface_xy[:, 0] - .25) * force[:, 1]).sum()
