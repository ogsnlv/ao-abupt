"""Use synthetic fixtures solely to exercise comparison and verification paths."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from test_training import make_dataset, tiny_config

from ab_upt import verification
from ab_upt.evaluation import coefficient_errors
from ab_upt.experiments import compare, experiment_config, fit
from ab_upt.optimization_example import load_predictors
from ab_upt.training import DEFAULT_FIELD_WEIGHTS
from ao_abupt.config import load_config

ROOT = Path(__file__).resolve().parents[1]


def test_ablation_changes_only_the_named_supervision(tmp_path):
    base = tiny_config(tmp_path, tmp_path)
    base["loss"]["field_weights"] = DEFAULT_FIELD_WEIGHTS.copy()
    surface = experiment_config(base, tmp_path, "no_volume_loss", 10)
    no_coefficients = experiment_config(base, tmp_path, "no_coefficient_loss", 10)
    assert no_coefficients["loss"]["coefficient_weight"] == 0.
    assert surface["loss"]["coefficient_weight"] == base["loss"]["coefficient_weight"]
    assert no_coefficients["loss"]["field_weights"] == base["loss"]["field_weights"]
    for key, weight in surface["loss"]["field_weights"].items():
        assert weight == (0. if key.startswith("volume_") else DEFAULT_FIELD_WEIGHTS[key])
    for key in ("dataset_dir", "sampling", "model"):
        assert base[key] == surface[key] == no_coefficients[key]


def test_ensemble_trains_and_scores_same_split_with_finite_gradients(tmp_path):
    dataset = make_dataset(tmp_path / "data")
    base = tiny_config(dataset, tmp_path)
    paths = []
    for seed in (13, 23):
        cfg = experiment_config(base, tmp_path, "coefficient_mlp", seed)
        summary = fit(cfg, "coefficient_mlp")
        assert summary["split_counts"] == {"train": 2, "validation": 1, "test": 1}
        assert not (Path(cfg["output_dir"]) / "test_metrics.json").exists()
        paths.append(summary["checkpoint"])
    output = tmp_path / "score"
    report = compare(paths, dataset, output, "test", "cpu")
    assert report["cases"] == report["groups"] == 1
    assert report["group_mae_bootstrap_95"] is None
    assert report["ensemble"]["cd"]["mean_std"] >= 0
    assert report["model"]["seeds"] == [13, 23]
    raw = pd.read_csv(output / "test_predictions.csv", dtype={"case_id": str})
    assert raw.case_id.tolist() == [f"{3:020x}"]
    predict, _, bounds, _ = load_predictors(paths, dataset, torch.device("cpu"))
    vector = torch.tensor(bounds["mean"], requires_grad=True)
    values = predict(vector, torch.tensor([[5.5, .1, 0., 1., -3.]]))
    assert values.shape == (2, 1, 3)
    gradient, = torch.autograd.grad(values.sum(), vector)
    assert torch.isfinite(gradient).all() and torch.count_nonzero(gradient) > 0
    with pytest.raises(ValueError, match="distinct training seeds"):
        load_predictors([paths[0]] * 2, dataset, torch.device("cpu"))


def test_group_bootstrap_does_not_give_most_sampled_shape_extra_weight():
    cases = pd.DataFrame({"case_id": ["1", "2", "3", "4"], "geometry_group": ["a", "a", "a", "b"],
                          "cl": [0., 0., 0., 1.], "cd": [.01] * 4, "cm": [0.] * 4,
                          "pred_cl": [0.] * 4, "pred_cd": [.01] * 4, "pred_cm": [0.] * 4})
    result = coefficient_errors(cases)
    assert result["mae"]["cl"] == .25
    assert result["group_mean_mae"]["cl"] == .5
    assert result["group_mae_bootstrap_95"]["cl"] == [0., 1.]
    assert coefficient_errors(cases) == result


def test_verification_plan_and_gate_exclude_training_data(tmp_path, monkeypatch):
    config_path, mission = ROOT / "config/workflow.uav.yaml", ROOT / "config/mission.uav.yaml"
    cfg = load_config(config_path)
    cfg["campaign"]["validation_gate"] = str(tmp_path / "validation_gate.json")
    (tmp_path / "validation_gate.json").write_text(json.dumps({"pilot_accepted": False}))
    monkeypatch.setattr(verification, "load_config", lambda *_: cfg)
    monkeypatch.setattr(verification, "build_meshes", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(verification, "_case_job", lambda *_a, **_kw: pytest.fail("solver before admission"))
    monkeypatch.setenv("WM_PROJECT_VERSION", "v2512")
    root = tmp_path / "verification"
    prep = verification.verify(config_path, mission, root, held_out_groups=2)
    assert prep == {"status": "prepared", "shapes": 2, "max_cases_per_shape": 84, "training_eligible": False}
    plan = json.loads((root / "verification_plan.json").read_text())
    assert {s["split"] for s in plan["shapes"]} == {"test"}
    assert len({s["group"] for s in plan["shapes"]}) == 2
    assert np.array_equal(plan["identity"]["scan_alpha_deg"], np.arange(-4, 11, 2))
    with pytest.raises(ValueError, match="protocol changed"):
        verification.verify(config_path, mission, root, held_out_groups=1)
    with pytest.raises(RuntimeError, match="matching completed"):
        verification.verify(config_path, mission, root, held_out_groups=2, execute=True)


def test_polar_comparison_replays_sweep_and_only_scores_confirmed_states(tmp_path, monkeypatch):
    from ab_upt import experiments
    from ao_abupt.config import project_paths
    from ao_abupt.dataset import CONDITION_COLUMNS, IDENTITY_COLUMNS
    from ao_abupt.geometry_catalog import sha256_file

    workflow = ROOT / "config/workflow.uav.yaml"
    cfg = load_config(workflow)
    cfg["campaign"].update(minimum_free_disk_gb=0, validation_gate=str(tmp_path / "gate.json"))
    (tmp_path / "gate.json").write_text("{}")
    monkeypatch.setattr(verification, "load_config", lambda _: cfg)
    monkeypatch.setattr(verification, "verify_validation_gate", lambda *_: None)
    monkeypatch.setattr(verification, "build_meshes", lambda *_a, **_kw: [])
    monkeypatch.setenv("WM_PROJECT_VERSION", "v2512")
    dataset = make_dataset(tmp_path / "data")
    schema = json.loads((dataset / "schema.json").read_text())
    schema.update(sampling=cfg["sampling"], geometry=cfg["airfoils"])
    (dataset / "schema.json").write_text(json.dumps(schema))
    with np.load(next(dataset.glob("*.npz"))) as sample:
        template = dict(sample)

    def synthetic_job(row, options, **_kwargs):
        paths = project_paths(options)
        if row["reynolds"] > 600000 and row["alpha_deg"] == 0:
            return {"qc": {"passed": False, "reasons": ["test_failure"]}}
        target = paths["results"] / f"{row['case_id']}.npz"
        values = {"cl": .1 * row["alpha_deg"], "cd": .01, "cm": -.04}
        with np.load(Path(row["airfoil_dir"]) / "geometry.npz") as source:
            fields = dict(template, geometry_xy=source["contour"], cst_vector=source["cst_vector"])
        fields.update({k: row[k] for k in IDENTITY_COLUMNS})
        fields.update(physical_condition=[row[k] for k in CONDITION_COLUMNS],
                      condition=[row[k] for k in ("log10_reynolds", "mach", "sin_alpha",
                                                  "cos_alpha", "log10_turbulence_intensity")],
                      coefficients=list(values.values()))
        np.savez(target, **fields)
        return {"qc": {"passed": True}, "result_sha256": sha256_file(target),
                "extraction": {"reference_coefficients": values}}

    monkeypatch.setattr(verification, "_case_job", synthetic_job)
    root = tmp_path / "audit"
    result = verification.verify(workflow, ROOT / "config/mission.uav.yaml", root, held_out_groups=1, execute=True)
    assert result["status"] == "failed"
    assert result["shapes"][0]["verified_states"] == 2
    monkeypatch.setattr(verification, "_case_job", lambda *_a, **_kw: pytest.fail("replay launched a solver"))

    def predict(_design, raw):
        cl = torch.where(raw[:, 0] > 5.6, .1 * torch.rad2deg(torch.atan2(raw[:, 2], raw[:, 3])), 0.)
        return torch.stack([cl, torch.full_like(cl, .012), torch.zeros_like(cl)], dim=1)[None]

    class Support:
        def assess(self, _vector):
            return {}

    monkeypatch.setattr(experiments, "load_predictors", lambda *_: (predict, Support(), {}, {}))
    comparison = experiments.compare_polars([], dataset, tmp_path / "scores", root, "cpu", workflow)
    assert comparison["states"] == 3 and comparison["cfd_confirmed"] == 2
    assert comparison["jointly_feasible"] == comparison["missed_confirmed_states"] == 1
    assert comparison["target_lift_cd_mae"] == pytest.approx(.002)
    altered = json.loads((root / "verification_report.json").read_text())
    altered["shapes"][0]["grid_results"]["refined"][0]["solution"]["cd"] *= 2
    (root / "verification_report.json").write_text(json.dumps(altered))
    with pytest.raises(ValueError, match="differs from the verified"):
        verification.read_verified_polars(root, workflow)
    (root / "verification_report.json").write_text(json.dumps(result))
    next(root.glob("shape-*/refined/results/*.receipt.json")).unlink()
    with pytest.raises(ValueError, match="Missing verification receipt"):
        verification.read_verified_polars(root, workflow)


def test_field_comparison_fit_does_not_score_test(tmp_path):
    config = tiny_config(make_dataset(tmp_path / "data"), tmp_path / "run")
    config["training"]["epochs"] = 1
    result = fit(config, "full")
    assert result["best_epoch"] == 0
    assert (tmp_path / "run/best.pt").is_file()
    assert not (tmp_path / "run/test_metrics.json").exists()
    assert fit(config, "full")["best_epoch"] == result["best_epoch"]
    assert not (tmp_path / "run/test_metrics.json").exists()


def test_coefficient_resume_replays_tail_and_rejects_incompatible_experiments(tmp_path):
    config = tiny_config(make_dataset(tmp_path / "data"), tmp_path / "run")
    config["training"]["epochs"] = 5
    result = fit(config, "coefficient_mlp")
    metrics = tmp_path / "run/metrics.json"
    original = json.loads(metrics.read_text())
    assert fit(config, "coefficient_mlp")["best_epoch"] == result["best_epoch"]
    assert json.loads(metrics.read_text()) == original
    metrics.unlink()
    fit(config, "coefficient_mlp")
    assert json.loads(metrics.read_text())["history"] == original["history"]
    config["training"]["seed"] += 1
    with pytest.raises(ValueError, match="Incompatible coefficient checkpoint"):
        fit(config, "coefficient_mlp")
    changed = torch.load(result["checkpoint"], weights_only=False, map_location="cpu")
    changed["signature"]["training"]["seed"] = 5
    torch.save(changed, tmp_path / "tampered.pt")
    with pytest.raises(ValueError, match="training identity"):
        load_predictors([tmp_path / "tampered.pt"], config["dataset_dir"], torch.device("cpu"))
