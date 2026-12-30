"""Checkpoint context fidelity without running optimization or allocating CUDA."""
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from ab_upt import optimization_example as optimization
from ab_upt.cst_torch import DifferentiableCSTAirfoil
from ab_upt.dataset_adapter import FLOW_CONVENTION, ABUPTAirfoilDataset, fidelity_from_schema
from ab_upt.training import CHECKPOINT_FORMAT_VERSION, signature_digest


def checkpoint():
    model = {"ndim": 2, "input_dim": 2, "output_dim_surface": 3,
             "output_dim_volume": 4, "condition_dim": 5}
    sampling = {"geometry_supernodes": 7, "surface_anchors": 9, "surface_queries": None,
                "volume_anchors": 11, "volume_queries": 13, "volume_box": [-3., 4., -1., 1.],
                "coordinate_scale": 1.}
    fidelity = fidelity_from_schema({"solver_family": "incompressible_steady_rans",
        "turbulence_model": "kOmegaSSTLM", "pressure_convention": "kinematic_gauge",
        "wall_shear_convention": "kinematic_m2_s2"})
    normalization = {name: {"mean": [0.] * width, "std": [1.] * width} for name, width in
                     (("condition", 5), ("surface_cp", 1), ("surface_ctau", 2), ("cst_vector", 18))}
    normalization["cst_vector"].update(min=[-1.] * 18, max=[1.] * 18)
    signature = {"model": model.copy(), "sampling": sampling, "training": {"seed": 31}}
    return {"model_config": model, "flow_convention": FLOW_CONVENTION, "fidelity": fidelity,
            "data_info": {"fidelity": fidelity, "fingerprint": "trained-data"},
            "format_version": CHECKPOINT_FORMAT_VERSION, "training_source_sha256": {"fixture": "a" * 64},
            "signature": signature, "training_configuration_sha256": signature_digest(signature),
            "normalization": normalization}


def test_optimizer_context_uses_checkpoint_counts_and_matches_training_anchor_sampler():
    state = checkpoint()
    sampling = optimization.checkpoint_sampling(state)
    device = torch.device("cpu")
    anchors = optimization.fixed_volume_anchors(device, sampling["volume_anchors"],
                                                sampling["volume_box"], np.random.default_rng(31))
    adapter_context = SimpleNamespace(volume_anchors=sampling["volume_anchors"],
                                      volume_box=sampling["volume_box"])
    expected = ABUPTAirfoilDataset._volume_anchor_points(adapter_context, np.random.default_rng(31))
    np.testing.assert_array_equal(anchors.numpy(), expected)
    queries = optimization.fixed_volume_anchors(device, sampling["volume_queries"],
                                                sampling["volume_box"], np.random.default_rng(32))
    layer = DifferentiableCSTAirfoil(n_points_per_side=17)
    vector = torch.tensor([.15] * 8 + [-.15] * 8 + [0., 0.])
    calls = []

    def model(**inputs):
        calls.append(inputs)
        assert inputs["geometry_supernode_idx"].shape == (7,)
        assert inputs["surface_anchor_position"].shape == (1, 9, 2)
        assert inputs["volume_anchor_position"].shape == (1, 11, 2)
        assert inputs["volume_query_position"].shape == (1, 13, 2)
        assert inputs["surface_query_position"].shape == (1, 32, 2)
        return {"surface_query_pressure": torch.zeros(32, 1),
                "surface_query_wallshearstress": torch.zeros(32, 2)}

    conditions = torch.tensor([[5.5, .05, 0., 1., -3.], [5.7, .08, .1, .9949874, -3.]])
    coefficients = optimization.evaluate_envelope(model, layer, vector, conditions,
        state["normalization"], anchors, queries, sampling)
    assert len(calls) == 2
    assert coefficients.shape == (2, 2)
    torch.testing.assert_close(coefficients, torch.zeros(2, 2))
    torch.testing.assert_close(calls[0]["geometry_supernode_idx"],
                               torch.from_numpy(np.linspace(0, 32, 7, dtype=np.int64)))


@pytest.mark.parametrize("change", ["missing_sampling", "scaled_coordinates", "partial_surface", "wrong_fields",
                                    "zero_std", "fidelity", "zero_anchors", "missing_seed"])
def test_incompatible_checkpoint_assumptions_fail_explicitly(change):
    state = deepcopy(checkpoint())
    if change == "missing_sampling":
        state["signature"]["sampling"].pop("geometry_supernodes")
    elif change == "scaled_coordinates":
        state["signature"]["sampling"]["coordinate_scale"] = 2.
    elif change == "partial_surface":
        state["signature"]["sampling"]["surface_queries"] = 10
    elif change == "wrong_fields":
        state["model_config"]["output_dim_volume"] = 5
    elif change == "zero_std":
        state["normalization"]["surface_cp"]["std"] = [0.]
    elif change == "fidelity":
        state["data_info"]["fidelity"] = dict(state["fidelity"], turbulence_model="kOmegaSST")
    elif change == "zero_anchors":
        state["signature"]["sampling"]["volume_anchors"] = 0
    else:
        state["signature"]["training"].pop("seed")
    with pytest.raises(ValueError):
        optimization.checkpoint_sampling(state)


def test_optimizer_refuses_conditions_from_a_different_dataset(monkeypatch):
    state = checkpoint()
    monkeypatch.setattr(optimization.torch, "load", lambda *_args, **_kwargs: state)
    monkeypatch.setattr(optimization, "validate_dataset", lambda _: (state["normalization"],
                                                                   dict(state["data_info"], fingerprint="other-data")))
    monkeypatch.setattr(optimization, "AnchoredBranchedUPT", lambda **_: pytest.fail("must reject before model allocation"))
    with pytest.raises(ValueError, match="dataset does not match"):
        optimization.main("trusted.pt", "different-data")


def test_optimizer_refuses_geometry_outside_its_differentiable_basis(tmp_path, monkeypatch):
    state = checkpoint()
    monkeypatch.setattr(optimization.torch, "load", lambda *_args, **_kwargs: state)
    monkeypatch.setattr(optimization, "validate_dataset", lambda _: (state["normalization"], state["data_info"]))
    monkeypatch.setattr(optimization, "AnchoredBranchedUPT", lambda **_: pytest.fail("must reject before model allocation"))
    vector = torch.tensor([.15] * 8 + [-.15] * 8 + [0., 0.])
    contour = DifferentiableCSTAirfoil(n_points_per_side=17)(vector).numpy()
    contour[4, 1] += .01
    np.savez(tmp_path / "sample.npz", cst_vector=vector.numpy(), geometry_xy=contour)
    pd.DataFrame([{"split": "train", "airfoil_id": "fixture", "result_path": "sample.npz"}]).to_csv(tmp_path / "index.csv", index=False)
    with pytest.raises(ValueError, match="differentiable CST basis"):
        optimization.main("trusted.pt", str(tmp_path))


@pytest.mark.parametrize("explicit", [False, True])
def test_optimization_uses_training_dataset_unless_overridden(tmp_path, monkeypatch, explicit):
    monkeypatch.chdir(tmp_path)
    expected = tmp_path / ("different" if explicit else "campaign/dataset")
    if not explicit:
        config = tmp_path / "config/training.uav.yaml"
        config.parent.mkdir()
        config.write_text("dataset_dir: ../campaign/dataset\noutput_dir: ../model\n")

    def inspect_inputs(checkpoints, dataset_dir, device):
        assert checkpoints == ["example.pt"]
        assert str(dataset_dir) == str(expected)
        raise ValueError("verified dataset path")

    monkeypatch.setattr(optimization, "load_predictors", inspect_inputs)
    with pytest.raises(ValueError, match="verified dataset path"):
        optimization.main("example.pt", dataset_dir=expected if explicit else None, device="cpu")
