"""Small CPU integration tests using the actual pinned upstream AB-UPT modules."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from ab_upt.dataset_adapter import integrate_surface_coefficients
from ab_upt.training import (
    FLOW_CONVENTION,
    predicted_pitching_moment,
    run_training,
    validate_dataset,
)
from ao_abupt.cst import CSTParameters, coordinates_from_cst
from ao_abupt.geometry_catalog import geometry_digest


def make_dataset(root: Path) -> Path:
    root.mkdir()
    rows = []
    rng = np.random.default_rng(17)
    angle = np.linspace(0, 2 * np.pi, 13, dtype=np.float32)
    normals = np.column_stack((np.cos(angle[:-1]), np.sin(angle[:-1])))
    for index, split in enumerate(("train", "train", "validation", "test")):
        path = root / f"{index:020x}.npz"
        offset = (0, 2, 10, 20)[index]
        cst = CSTParameters(np.full(8, .155 + .005 * index), np.full(8, -.14 - .005 * index))
        geometry = coordinates_from_cst(cst, 7)
        surface = (geometry[:-1] + geometry[1:]) / 2
        identity = {"case_id": path.stem, "airfoil_id": f"foil{index}", "geometry_group": f"group{index}",
                        "geometry_sha256": geometry_digest(geometry), "split": split}
        physical = [10 ** (5.5 + 0.1 * index), .1 + .01 * index, np.rad2deg(.02 * index), .001]
        np.savez_compressed(
            path, **identity, physical_condition=physical,
            flow_convention=np.array(FLOW_CONVENTION),
            qc_passed=np.array(True),
            solver_family=np.array("incompressible_steady_rans"),
            turbulence_model=np.array("kOmegaSSTLM"),
            pressure_convention=np.array("kinematic_gauge"),
            wall_shear_convention=np.array("kinematic_m2_s2"),
            geometry_xy=geometry,
            cst_vector=cst.vector().astype(np.float32),
            condition=np.array([5.5 + 0.1 * index, 0.1 + 0.01 * index,
                                np.sin(0.02 * index), np.cos(0.02 * index), -3.0], dtype=np.float32),
            surface_xy=surface,
            surface_normal=normals,
            surface_ds_over_c=np.full(len(surface), 1 / len(surface), dtype=np.float32),
            surface_cp=np.sin(angle[:-1]).astype(np.float32),
            surface_ctau=rng.normal(0, 0.01, (len(surface), 2)).astype(np.float32),
            volume_xy=rng.uniform([-0.5, -0.5], [1.5, 0.5], (24, 2)).astype(np.float32),
            volume_cp=np.full(24, offset, dtype=np.float32),
            volume_velocity=rng.normal(0, 0.5, (24, 2)).astype(np.float32),
            volume_vorticity=rng.normal(0, 0.1, 24).astype(np.float32),
            coefficients=np.array([-0.5, 0.01, 0.0], dtype=np.float32),
        )
        rows.append({**identity, "reynolds": physical[0], "mach": physical[1],
                     "alpha_deg": physical[2], "turbulence_intensity": physical[3],
                     "cl": -.5, "cd": .01, "cm": 0., "result_path": path.name,
                     "result_sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    pd.DataFrame(rows).to_csv(root / "index.csv", index=False)
    (root / "schema.json").write_text(json.dumps({"version": 3, "flow_convention": FLOW_CONVENTION,
        "solver_family": "incompressible_steady_rans", "pressure_convention": "kinematic_gauge",
        "turbulence_model": "kOmegaSSTLM",
        "wall_shear_convention": "kinematic_m2_s2"}))
    # Deliberately wrong prepacked moments: trainer must recompute train-only.
    (root / "normalization.json").write_text("{}")
    return root


def tiny_config(root: Path, output: Path) -> dict:
    return {
        "dataset_dir": str(root), "output_dir": str(output),
        "model": {"dim": 24, "num_heads": 3, "geometry_depth": 1, "blocks": "psc",
                  "num_surface_blocks": 1, "num_volume_blocks": 1, "radius": 0.5,
                  "gradient_checkpointing": True},
        "sampling": {"geometry_supernodes": 4, "surface_anchors": 4,
                     "surface_queries": None, "volume_anchors": 6, "volume_queries": 8,
                     "evaluation_volume_queries": 12},
        "training": {"device": "cpu", "precision": "float32", "epochs": 2,
                     "seed": 31, "gradient_accumulation": 2, "learning_rate": 0.001},
        "loss": {"coefficient_weight": 0.01},
    }


def test_train_only_normalization_and_geometry_split_guard(tmp_path):
    root = make_dataset(tmp_path / "data")
    normalization, info = validate_dataset(root)
    assert normalization["volume_cp"]["mean"] == [1.0]
    assert normalization["volume_cp"]["count"] == 48
    assert info["normalization_fit_split"] == "train"
    assert info["fidelity"]["solver_family"] == "incompressible_steady_rans"
    assert info["fidelity"]["turbulence_model"] == "kOmegaSSTLM"
    assert "no compressibility physics" in info["fidelity"]["mach_interpretation"]
    frame = pd.read_csv(root / "index.csv")
    frame.loc[2, "airfoil_id"] = "foil0"
    frame.to_csv(root / "index.csv", index=False)
    with pytest.raises(ValueError, match="Geometry leakage"):
        validate_dataset(root)


def test_legacy_flow_convention_is_rejected(tmp_path):
    root = make_dataset(tmp_path / "data")
    (root / "schema.json").write_text("{}")
    with pytest.raises(ValueError, match="regenerate legacy CFD"):
        validate_dataset(root)


def test_changed_sample_is_rejected(tmp_path):
    root = make_dataset(tmp_path / "data")
    path = next(root.glob("*.npz"))
    with path.open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="checksum mismatch"):
        validate_dataset(root)


def test_mixed_solver_fidelity_is_rejected_even_with_valid_checksum(tmp_path):
    root = make_dataset(tmp_path / "data")
    index = pd.read_csv(root / "index.csv", dtype={"case_id": str})
    path = root / index.iloc[0].result_path
    with np.load(path) as archive:
        arrays = {name: archive[name] for name in archive.files}
    arrays.update(solver_family=np.array("compressible_steady_rans"),
                  pressure_convention=np.array("absolute_Pa"), wall_shear_convention=np.array("dynamic_Pa"))
    np.savez_compressed(path, **arrays)
    index.loc[0, "result_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    index.to_csv(root / "index.csv", index=False)
    with pytest.raises(ValueError, match="Incompatible sample solver_family"):
        validate_dataset(root)


@pytest.mark.parametrize("location", ["schema", "sample"])
@pytest.mark.parametrize("model", [None, "kOmegaSST"])
def test_missing_or_mixed_turbulence_model_is_rejected(tmp_path, location, model):
    root = make_dataset(tmp_path / "data")
    if location == "schema":
        schema_path = root / "schema.json"
        schema = json.loads(schema_path.read_text())
        if model is None:
            schema.pop("turbulence_model")
        else:
            schema["turbulence_model"] = model
        schema_path.write_text(json.dumps(schema))
    else:
        index = pd.read_csv(root / "index.csv", dtype={"case_id": str})
        path = root / index.iloc[0].result_path
        with np.load(path) as sample:
            arrays = {key: sample[key] for key in sample.files}
        if model is None:
            arrays.pop("turbulence_model")
        else:
            arrays["turbulence_model"] = np.array(model)
        np.savez_compressed(path, **arrays)
        index.loc[0, "result_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        index.to_csv(root / "index.csv", index=False)
    with pytest.raises(ValueError, match="turbulence_model"):
        validate_dataset(root)


def test_surface_force_uses_positive_alpha_positive_z():
    alpha = torch.tensor(0.3)
    condition = torch.stack([torch.tensor(6.), torch.tensor(0.1),
                             alpha.sin(), alpha.cos(), torch.tensor(-3.)])
    cp = torch.zeros(1, 1)
    normal = torch.tensor([[0., 1.]])
    traction = torch.tensor([[0.2, 0.7]])
    result = integrate_surface_coefficients(cp, traction, normal, torch.ones(1), condition)
    expected = torch.stack([-0.2 * alpha.sin() + 0.7 * alpha.cos(),
                            0.2 * alpha.cos() + 0.7 * alpha.sin()])
    torch.testing.assert_close(result, expected)


def test_pitching_moment_uses_positive_y_axis_and_quarter_chord():
    class IdentityNormalization:
        def denormalize(self, _name, tensor):
            return tensor

    prediction = {"surface_query_pressure": torch.zeros(2, 1),
                  "surface_query_wallshearstress": torch.tensor([[2., 3.], [-1., 4.]])}
    auxiliary = {"surface_full_coverage": True, "surface_query_normal": torch.zeros(2, 2),
                 "surface_query_ds_over_c": torch.tensor([.2, .3])}
    xy = torch.tensor([[.75, .1], [.1, -.2]])
    # r cross F projected on +y is z Fx - (x-c/4) Fz.
    expected = (.1 * 2. - .5 * 3.) * .2 + ((-.2) * (-1.) - (-.15) * 4.) * .3
    actual = predicted_pitching_moment(IdentityNormalization(), prediction, auxiliary, xy)
    torch.testing.assert_close(actual, torch.tensor(expected))


def test_actual_upstream_train_resume_and_heldout_metrics(tmp_path):
    # Missing compiled dependencies should fail explicitly when train extras are
    # requested, while permitting geometry-only installs to run other tests.
    pytest.importorskip("torch_geometric")
    pytest.importorskip("torch_scatter")
    pytest.importorskip("torch_cluster")
    torch.set_num_threads(2)
    root = make_dataset(tmp_path / "data")
    uninterrupted = tiny_config(root, tmp_path / "full")
    completed = run_training(uninterrupted)
    assert completed["status"] == "completed"
    assert completed["termination_reason"] == "max_epochs"
    assert completed["test"]["cases"] == 1
    assert completed["test"]["volume_query_limit_per_case"] == 12
    assert np.isfinite(completed["test"]["loss"])
    assert "coefficient_mae" in completed["test"]
    assert set(completed["test"]["coefficient_mae"]) == {"cl", "cd", "cm"}
    assert completed["test"]["evaluation_measure"]["not_a_physical_volume_integral"] is True
    paused = tiny_config(root, tmp_path / "resumed")
    first = run_training(paused, epochs_this_run=1)
    assert first["status"] == "paused_at_epoch_boundary"
    assert not (tmp_path / "resumed/test_metrics.json").exists()
    resumed = run_training(paused, resume=tmp_path / "resumed/last.pt")
    assert resumed["global_step"] == completed["global_step"] == 2
    left = torch.load(tmp_path / "full/last.pt", weights_only=False, map_location="cpu")
    right = torch.load(tmp_path / "resumed/last.pt", weights_only=False, map_location="cpu")
    for name, value in left["model"].items():
        torch.testing.assert_close(value, right["model"][name], atol=0, rtol=0)
    assert left["normalization"]["volume_cp"]["mean"] == [1.0]
    assert right["flow_convention"] == FLOW_CONVENTION
    assert right["fidelity"]["solver_family"] == "incompressible_steady_rans"
    assert right["fidelity"]["turbulence_model"] == "kOmegaSSTLM"
    assert left["run_info"]["upstream_commit"] == "2211068fd58600c52ed38de692f020e2d2b7c987"
    assert right["training_source_sha256"] == right["run_info"]["training_source_sha256"]
    assert right["training_configuration_sha256"] == completed["training_configuration_sha256"]
    assert completed["training_source_sha256"] == right["training_source_sha256"]
    # An otherwise valid checkpoint cannot advertise a different closure model.
    right["fidelity"] = dict(right["fidelity"], turbulence_model="kOmegaSST")
    invalid_checkpoint = tmp_path / "resumed/wrong_model.pt"
    torch.save(right, invalid_checkpoint)
    with pytest.raises(ValueError, match="checkpoint fidelity differs"):
        run_training(paused, resume=invalid_checkpoint)


def test_resume_rejects_changed_training_identity_and_legacy_checkpoints(tmp_path, monkeypatch):
    from ao_abupt import campaign

    pytest.importorskip("torch_geometric")
    pytest.importorskip("torch_scatter")
    pytest.importorskip("torch_cluster")
    torch.set_num_threads(2)
    config = tiny_config(make_dataset(tmp_path / "data"), tmp_path / "model")
    first = run_training(config, epochs_this_run=1)
    output = Path(config["output_dir"])
    checkpoint = output / "last.pt"
    saved = torch.load(checkpoint, weights_only=False, map_location="cpu")
    recorded = json.loads((output / "run_info.json").read_text())
    assert saved["format_version"] == 3
    assert recorded["training_source_sha256"] == first["training_source_sha256"]
    assert recorded["training_configuration_sha256"] == saved["training_configuration_sha256"]
    committed = {path.name: path.read_bytes() for path in output.iterdir()}

    changed_sources = dict(saved["training_source_sha256"])
    changed_sources["ab_upt/model_2d_conditioned.py"] = "changed implementation"
    with monkeypatch.context() as changed:
        changed.setattr(campaign, "_training_source_hashes", lambda: changed_sources)
        with pytest.raises(ValueError, match="implementation differs.*new output root and retrain"):
            run_training(config, resume=checkpoint)
    assert {path.name: path.read_bytes() for path in output.iterdir()} == committed

    legacy = dict(saved, format_version=2)
    legacy.pop("training_source_sha256")
    legacy_path = tmp_path / "legacy.pt"
    torch.save(legacy, legacy_path)
    # A companion best checkpoint exists, so schema rejection is the reason.
    torch.save(saved, tmp_path / "best.pt")
    with pytest.raises(ValueError, match="checkpoint schema.*new output root and retrain"):
        run_training(config, resume=legacy_path)

    changed_config = dict(config, loss={"coefficient_weight": 0.02})
    with pytest.raises(ValueError, match="configuration or train normalization differs"):
        run_training(changed_config, resume=checkpoint)
    assert {path.name: path.read_bytes() for path in output.iterdir()} == committed

    # last.pt alone is insufficient when the selected best model was trained
    # with different code, even though the dataset and settings still match.
    best_path = output / "best.pt"
    best = torch.load(best_path, weights_only=False, map_location="cpu")
    torch.save(dict(best, training_source_sha256=changed_sources), best_path)
    with pytest.raises(ValueError, match="implementation differs"):
        run_training(config, resume=checkpoint)
    best_path.write_bytes(committed["best.pt"])
    assert {path.name: path.read_bytes() for path in output.iterdir()} == committed


def test_early_stopping_survives_planned_pauses_and_tests_best_once(tmp_path, monkeypatch):
    pytest.importorskip("torch_geometric")
    pytest.importorskip("torch_scatter")
    pytest.importorskip("torch_cluster")
    torch.set_num_threads(2)
    root = make_dataset(tmp_path / "data")
    config = tiny_config(root, tmp_path / "early")
    config["training"].update(epochs=8, early_stopping_patience=2, min_epochs=4)
    validation_losses = iter((1.0, 2.0, 2.0, 2.0))
    test_calls = []

    def controlled_evaluation(model, dataset, device, precision, loss_config):
        if dataset.frame["split"].iloc[0] == "validation":
            return {"loss": next(validation_losses), "cases": 1}
        # Actual optimization is exercised, while controlled validation values
        # force a plateau. Test must evaluate epoch zero's best model, not last.
        best = torch.load(tmp_path / "early/best.pt", weights_only=False, map_location="cpu")
        for name, value in model.state_dict().items():
            torch.testing.assert_close(value, best["model"][name], rtol=0, atol=0)
        test_calls.append(best["epoch"])
        return {"loss": 3.0, "cases": 1}

    monkeypatch.setattr("ab_upt.training.evaluate", controlled_evaluation)
    first = run_training(config, epochs_this_run=2)
    assert first["status"] == "paused_at_epoch_boundary"
    assert first["epochs_without_improvement"] == 1
    checkpoint = tmp_path / "early/last.pt"
    saved = torch.load(checkpoint, weights_only=False, map_location="cpu")
    assert saved["epochs_without_improvement"] == 1
    assert test_calls == []
    second = run_training(config, resume=checkpoint, epochs_this_run=1)
    assert second["status"] == "paused_at_epoch_boundary"  # min_epochs is not reached
    assert second["epochs_without_improvement"] == 2
    assert not (tmp_path / "early/test_metrics.json").exists()
    finished = run_training(config, resume=checkpoint)
    assert finished["status"] == "completed"
    assert finished["termination_reason"] == "early_stopping"
    assert finished["completed_epochs"] == finished["global_step"] == 4
    assert finished["epochs_without_improvement"] == 3
    assert finished["best_epoch"] == 0
    assert test_calls == [0]
    saved = torch.load(checkpoint, weights_only=False, map_location="cpu")
    assert saved["termination_reason"] == "early_stopping"
    assert saved["epoch"] == 3
    assert run_training(config, resume=checkpoint) == finished
    assert test_calls == [0]  # no repeated test exposure on a finished-run resume


def test_interrupted_final_metrics_write_recovers_from_committed_checkpoint(tmp_path, monkeypatch):
    import ab_upt.training as training_module

    pytest.importorskip("torch_geometric")
    pytest.importorskip("torch_scatter")
    pytest.importorskip("torch_cluster")
    torch.set_num_threads(2)
    config = tiny_config(make_dataset(tmp_path / "data"), tmp_path / "model")
    config["training"]["epochs"] = 1
    output = Path(config["output_dir"])
    replace = training_module.os.replace
    evaluation = training_module.evaluate
    splits = []

    def observed_evaluation(model, dataset, *args):
        splits.append(dataset.frame["split"].iloc[0])
        return evaluation(model, dataset, *args)

    def interrupted_replace(source, destination):
        if Path(destination).name == "test_metrics.json":
            # A killed writer can leave an arbitrary temporary prefix, but
            # must never expose it as the committed final JSON document.
            Path(source).write_text('{"unfinished":')
            raise OSError("simulated interruption before atomic final-metrics commit")
        return replace(source, destination)

    monkeypatch.setattr(training_module, "evaluate", observed_evaluation)
    monkeypatch.setattr(training_module.os, "replace", interrupted_replace)
    with pytest.raises(OSError, match="atomic final-metrics"):
        run_training(config)
    assert not (output / "test_metrics.json").exists()
    assert (output / "test_metrics.json.tmp").exists()
    checkpoint = output / "last.pt"
    committed_bytes = checkpoint.read_bytes()
    assert torch.load(checkpoint, weights_only=False, map_location="cpu")["termination_reason"] == "max_epochs"
    monkeypatch.setattr(training_module.os, "replace", replace)
    completed = run_training(config, resume=checkpoint)
    assert completed["status"] == "completed"
    assert completed["completed_epochs"] == 1
    assert checkpoint.read_bytes() == committed_bytes  # no repeated optimization
    assert json.loads((output / "test_metrics.json").read_text()) == completed
    assert not (output / "test_metrics.json.tmp").exists()
    assert splits == ["validation", "test", "test"]
    assert run_training(config, resume=checkpoint) == completed
    assert splits == ["validation", "test", "test"]  # committed completion does not retest


@pytest.mark.parametrize("column,value", [
    ("alpha_deg", 80.), ("alpha_deg", 360.), ("reynolds", 22.), ("mach", .001),
    ("turbulence_intensity", .008), ("cd", .013), ("geometry_group", "other-group"),
    ("case_id", "other-case"), ("airfoil_id", "other-shape"), ("geometry_sha256", "a" * 64),
])
def test_index_must_agree_with_verified_npz(tmp_path, column, value):
    root = make_dataset(tmp_path / "data")
    frame = pd.read_csv(root / "index.csv", dtype={"case_id": str})
    frame.loc[0, column] = value
    frame.to_csv(root / "index.csv", index=False)
    with pytest.raises(ValueError, match="condition|coefficients|identity"):
        validate_dataset(root)


def test_copied_sample_cannot_cross_splits_under_new_ids(tmp_path):
    root = make_dataset(tmp_path / "data")
    frame = pd.read_csv(root / "index.csv", dtype={"case_id": str})
    (root / frame.loc[3, "result_path"]).write_bytes((root / frame.loc[0, "result_path"]).read_bytes())
    frame.loc[3, "result_sha256"] = frame.loc[0, "result_sha256"]
    frame.to_csv(root / "index.csv", index=False)
    with pytest.raises(ValueError, match="Duplicate sample content"):
        validate_dataset(root)


def test_geometry_digest_cannot_cross_splits(tmp_path):
    root = make_dataset(tmp_path / "data")
    frame = pd.read_csv(root / "index.csv", dtype={"case_id": str})
    frame.loc[3, "geometry_sha256"] = frame.loc[0, "geometry_sha256"]
    frame.to_csv(root / "index.csv", index=False)
    with pytest.raises(ValueError, match="Geometry leakage"):
        validate_dataset(root)


@pytest.mark.parametrize("name,value,reason", [
    ("condition", np.array([5.5, .1, .8, .6, -3.]), "condition"),
    ("qc_passed", np.array(False), "QC"),
    ("qc_passed", np.array(1), "QC"),
    ("surface_ds_over_c", np.zeros(12), "weights"),
    ("geometry_xy", np.zeros((13, 2)), "geometry digest"),
    ("volume_velocity", np.zeros((28, 2)), "shape mismatch"),
])
def test_updated_digest_does_not_make_invalid_arrays_acceptable(tmp_path, name, value, reason):
    root = make_dataset(tmp_path / "data")
    frame = pd.read_csv(root / "index.csv", dtype={"case_id": str})
    path = root / frame.loc[0, "result_path"]
    with np.load(path, allow_pickle=False) as sample:
        payload = dict(sample)
    payload[name] = value
    np.savez(path, **payload)
    frame.loc[0, "result_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    frame.to_csv(root / "index.csv", index=False)
    with pytest.raises(ValueError, match=reason):
        validate_dataset(root)


@pytest.mark.parametrize("change", ["none", "side", "normal", "order", "nonbinary"])
def test_dataset_validates_serialized_surface_layout(tmp_path, change):
    root = make_dataset(tmp_path / "data")
    frame = pd.read_csv(root / "index.csv", dtype={"case_id": str}, float_precision="round_trip")
    path = root / frame.loc[0, "result_path"]
    with np.load(path, allow_pickle=False) as original:
        data = dict(original)
    segments = np.diff(data["geometry_xy"], axis=0)
    lengths = np.linalg.norm(segments, axis=1)
    normals = np.column_stack((segments[:, 1], -segments[:, 0])) / lengths[:, None]
    data["surface_normal"] = normals
    data["surface_is_upper"] = (normals[:, 1] > 0).astype(np.uint8)
    if change == "side":
        data["surface_is_upper"][0] = 0
    elif change == "normal":
        data["surface_normal"][0] *= -1
    elif change == "order":
        for key, array in data.items():
            if key.startswith("surface_"):
                array[[0, 1]] = array[[1, 0]]
    elif change == "nonbinary":
        data["surface_is_upper"][0] = 2
    np.savez_compressed(path, **data)
    frame.loc[0, "result_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    frame.to_csv(root / "index.csv", index=False)
    if change == "none":
        validate_dataset(root)
    else:
        with pytest.raises(ValueError, match="Surface faces|Surface side"):
            validate_dataset(root)
