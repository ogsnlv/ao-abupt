import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ab_upt.dataset_adapter import ABUPTAirfoilDataset
from ao_abupt.dataset import pack_dataset
from ao_abupt.geometry_catalog import geometry_digest
from ao_abupt.naca import naca4_coordinates


@pytest.mark.parametrize("turbulence_model", ["kOmegaSST", "kOmegaSSTLM"])
@pytest.mark.parametrize("case_id", ["00123456789012345678", "synthetic-case-0001"])
def test_pack_and_cad_conditioned_adapter(tmp_path: Path, turbulence_model, case_id):
    family = "incompressible_steady_rans"
    root = tmp_path / "work"
    (root / "manifests").mkdir(parents=True)
    (root / "results").mkdir()
    rows = []
    for i, split in enumerate(("train", "validation")):
        geometry = naca4_coordinates(("0012", "2412")[i], n_points_per_side=6)
        identity = {"case_id": case_id if i == 0 else f"{i+1:020x}", "airfoil_id": f"foil{i}", "split": split,
                        "geometry_group": f"group{i}", "geometry_sha256": geometry_digest(geometry)}
        result = root / "results" / f"case{i}.npz"
        segments = np.diff(geometry, axis=0)
        length = np.linalg.norm(segments, axis=1)
        surface_xy = ((geometry[:-1] + geometry[1:]) / 2).astype(np.float32)
        normals = np.column_stack([segments[:, 1], -segments[:, 0]]) / length[:, None]
        volume_xy = np.random.default_rng(i).normal(size=(100, 2)).astype(np.float32)
        np.savez_compressed(
            result, **identity, physical_condition=[1e6, 0.3, 0, .001],
            flow_convention=np.array("positive_alpha_positive_z_v1"),
            qc_passed=np.array(True),
            solver_family=np.array(family),
            turbulence_model=np.array(turbulence_model),
            pressure_convention=np.array("kinematic_gauge"),
            wall_shear_convention=np.array("kinematic_m2_s2"),
            geometry_xy=geometry,
            cst_vector=np.linspace(-0.2, 0.2, 18, dtype=np.float32) + i * 0.01,
            condition=np.array([6.0, 0.3, 0.0, 1.0, -3.0], dtype=np.float32),
            surface_xy=surface_xy,
            surface_normal=normals.astype(np.float32),
            surface_ds_over_c=length.astype(np.float32),
            surface_cp=np.linspace(-1, 1, 10, dtype=np.float32),
            surface_ctau=np.zeros((10, 2), dtype=np.float32),
            surface_y_plus=np.ones(10, dtype=np.float32),
            surface_is_upper=(np.arange(10) < 5).astype(np.uint8),
            volume_xy=volume_xy,
            volume_cp=np.linspace(-0.2, 0.2, 100, dtype=np.float32),
            volume_velocity=np.ones((100, 2), dtype=np.float32),
            volume_vorticity=np.linspace(-2, 2, 100, dtype=np.float32),
            coefficients=np.array([0.5, 0.02, -0.01], dtype=np.float32),
            integrated_coefficients=np.array([0.5, 0.02], dtype=np.float32),
        )
        rows.append(
            {
                **identity,
                "airfoil_name": f"foil{i}",
                "result_path": str(result),
                "result_sha256": hashlib.sha256(result.read_bytes()).hexdigest(),
                "status": "extracted",
                "reynolds": 1e6,
                "mach": 0.3,
                "alpha_deg": 0,
                "turbulence_intensity": 0.001,
                "cl": 0.5,
                "cd": 0.02,
                "cm": -0.01,
            }
        )
    pd.DataFrame(rows).to_csv(root / "manifests" / "cases.csv", index=False)
    cfg = {"project": {"root": str(root)}, "solver": {"family": family, "turbulence_model": turbulence_model}}
    pack_dataset(cfg)

    dataset = ABUPTAirfoilDataset(
        root / "dataset",
        split="train",
        geometry_supernodes=4,
        surface_anchors=5,
        surface_queries=None,
        volume_anchors=20,
        volume_queries=30,
    )
    sample = dataset[0]
    assert dataset.fidelity["turbulence_model"] == turbulence_model
    assert sample["model_input"]["surface_anchor_position"].shape == (1, 5, 2)
    assert sample["model_input"]["surface_query_position"].shape == (1, 10, 2)
    assert sample["model_input"]["volume_anchor_position"].shape == (1, 20, 2)
    assert sample["model_input"]["volume_query_position"].shape == (1, 30, 2)
    assert "surface_anchor_pressure" not in sample["target"]
    assert sample["auxiliary"]["surface_full_coverage"] is True
    assert sample["auxiliary"]["case_id"] == rows[0]["case_id"]
    anchors = sample["model_input"]["volume_anchor_position"]
    if case_id.startswith("00"):
        original = np.random.default_rng(int(case_id[:16], 16) % (2**32))
        np.testing.assert_array_equal(anchors[0].numpy(), dataset._volume_anchor_points(original))
    dataset.set_epoch(1)
    assert not np.array_equal(anchors, dataset[0]["model_input"]["volume_anchor_position"])
    dataset.set_epoch(0)
    np.testing.assert_array_equal(anchors, dataset[0]["model_input"]["volume_anchor_position"])
    for key in ("result_sha256", "geometry_group"):
        pd.DataFrame(rows).drop(columns=key).to_csv(root / "manifests/cases.csv", index=False)
        with pytest.raises(ValueError, match=key):
            pack_dataset(cfg)
