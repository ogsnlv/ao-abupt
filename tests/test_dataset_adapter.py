from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ab_upt.dataset_adapter import ABUPTAirfoilDataset
from aerofoam_upt.dataset import pack_dataset
from aerofoam_upt.naca import naca4_coordinates


@pytest.mark.parametrize("family", ["compressible_steady_rans", "incompressible_steady_rans"])
@pytest.mark.parametrize("turbulence_model", ["kOmegaSST", "kOmegaSSTLM"])
def test_pack_and_cad_conditioned_adapter(tmp_path: Path, family, turbulence_model):
    root = tmp_path / "work"
    (root / "manifests").mkdir(parents=True)
    (root / "results").mkdir()
    geometry = naca4_coordinates("0012", n_points_per_side=6).astype(np.float32)
    rows = []
    for i, split in enumerate(("train", "validation")):
        result = root / "results" / f"case{i}.npz"
        surface_x = np.linspace(0, 1, 10, dtype=np.float32)
        surface_xy = np.column_stack([surface_x, 0.05 * np.sin(np.pi * surface_x)]).astype(np.float32)
        volume_xy = np.random.default_rng(i).normal(size=(100, 2)).astype(np.float32)
        np.savez_compressed(
            result,
            flow_convention=np.array("positive_alpha_positive_z_v1"),
            qc_passed=np.array(True),
            solver_family=np.array(family),
            turbulence_model=np.array(turbulence_model),
            pressure_convention=np.array("kinematic_gauge" if family.startswith("incompressible") else "absolute_Pa"),
            wall_shear_convention=np.array("kinematic_m2_s2" if family.startswith("incompressible") else "dynamic_Pa"),
            geometry_xy=geometry,
            cst_vector=np.linspace(-0.2, 0.2, 18, dtype=np.float32) + i * 0.01,
            condition=np.array([6.0, 0.3, 0.0, 1.0, -3.0], dtype=np.float32),
            surface_xy=surface_xy,
            surface_normal=np.tile(np.array([[0, 1]], dtype=np.float32), (10, 1)),
            surface_ds_over_c=np.full(10, 0.1, dtype=np.float32),
            surface_cp=np.linspace(-1, 1, 10, dtype=np.float32),
            surface_ctau=np.zeros((10, 2), dtype=np.float32),
            surface_y_plus=np.ones(10, dtype=np.float32),
            surface_is_upper=np.ones(10, dtype=np.uint8),
            volume_xy=volume_xy,
            volume_cp=np.linspace(-0.2, 0.2, 100, dtype=np.float32),
            volume_velocity=np.ones((100, 2), dtype=np.float32),
            volume_vorticity=np.linspace(-2, 2, 100, dtype=np.float32),
            coefficients=np.array([0.5, 0.02, -0.01], dtype=np.float32),
            integrated_coefficients=np.array([0.5, 0.02], dtype=np.float32),
        )
        rows.append(
            {
                "case_id": f"{i+1:020x}",
                "airfoil_id": f"foil{i}",
                "airfoil_name": f"foil{i}",
                "split": split,
                "result_path": str(result),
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
    # A mixed-fidelity file must not enter a homogeneous training dataset.
    with np.load(result, allow_pickle=False) as contents:
        corrupted = {key: contents[key] for key in contents.files}
    for bad_model in (None, "kOmegaSST" if turbulence_model == "kOmegaSSTLM" else "kOmegaSSTLM"):
        if bad_model is None:
            corrupted.pop("turbulence_model")
        else:
            corrupted["turbulence_model"] = np.array(bad_model)
        np.savez_compressed(result, **corrupted)
        with pytest.raises(ValueError, match="incompatible turbulence_model"):
            pack_dataset(cfg)
    corrupted["turbulence_model"] = np.array(turbulence_model)
    corrupted["solver_family"] = np.array("other_fidelity")
    np.savez_compressed(result, **corrupted)
    with pytest.raises(ValueError, match="incompatible solver_family"):
        pack_dataset(cfg)
