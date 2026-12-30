"""Validate study construction and gates without executing CFD."""
from __future__ import annotations

import json
import math
import os
import signal
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import yaml

from ao_abupt import validation

CONFIG = Path(__file__).resolve().parents[1] / "config/workflow.uav.yaml"


def gate_fixture():
    plan = {
        "studies": validation.prescribed_studies(), "study_signature": "test",
        "campaign_configuration_sha256": "config", "base_config_sha256": "config",
        "schema_version": 2, "cfd_source_sha256": {}, "reference_sha256": {},
        "first_cell_sizing_reynolds": 1e6,
        "criteria": {"medium_fine_absolute": validation.MESH_TOLERANCES,
                     "domain_absolute": validation.MESH_TOLERANCES,
                     "reference_absolute": validation.REFERENCE_TOLERANCES,
                     "naca_zero_absolute": {"cl": .005, "cm": .002}},
        "reference_rows": {"e387_medium": {"cl": .817, "cd": .0105},
                           "e387_secondary": {"cl": .833, "cd": .0084}},
    }
    results = {study["name"]: {"status": "accepted", "qc": {"passed": True},
               "coefficients": {"cl": .817, "cd": .0105, "cm": -.02}} for study in plan["studies"]}
    results["e387_secondary"]["coefficients"].update(cl=.833, cd=.0084)
    results["naca0012_zero"]["coefficients"].update(cl=0., cm=0.)
    results["naca0012_positive"]["coefficients"].update(cl=.4)
    return plan, results


def test_predeclared_gates_require_qc_grid_domain_reference_and_sign():
    plan, results = gate_fixture()
    assert validation.assess_results(plan, results)["pilot_accepted"]
    # Coarse-grid/Tu coefficient changes are reported, not tuned against data.
    information_only = deepcopy(results)
    information_only["e387_tu"]["coefficients"]["cl"] += .2
    information_only["e387_coarse"]["coefficients"]["cl"] += .2
    assert validation.assess_results(plan, information_only)["pilot_accepted"]
    for study, field, value in (("e387_fine", "cd", .012), ("e387_domain", "cm", -.025),
                                 ("e387_secondary", "cl", .9), ("naca0012_zero", "cl", .006),
                                 ("naca0012_positive", "cl", -.4)):
        changed = deepcopy(results)
        changed[study]["coefficients"][field] = value
        assert not validation.assess_results(plan, changed)["pilot_accepted"]
    results["e387_tu"]["qc"]["passed"] = False
    assert not validation.assess_results(plan, results)["pilot_accepted"]
    assert not validation.assess_results(plan, {})["pilot_accepted"]


@pytest.mark.parametrize(("reynolds_bounds", "campaign_chord"), [([2e5, 1e6], .3), ([1.5e5, 1.5e6], 1.)])
def test_explicit_states_and_first_cells_use_campaign_max_re(tmp_path, monkeypatch, reynolds_bounds,
                                                            campaign_chord):
    # Isolate rendered-input identity checks from unrelated source changes.
    monkeypatch.setattr("ao_abupt.campaign._cfd_source_hashes", lambda: {"fixture": "stable"})
    original_build = validation.build_meshes

    def dry_mesh(*args, **kwargs):
        assert kwargs.get("execute") is False
        return original_build(*args, **kwargs)

    monkeypatch.setattr(validation, "build_meshes", dry_mesh)
    base = yaml.safe_load(CONFIG.read_text())
    base["sampling"]["reynolds"] = reynolds_bounds
    base["sampling"]["thermodynamic_state"]["chord_m"] = campaign_chord
    config_path = tmp_path / "campaign.yaml"
    config_path.write_text(yaml.safe_dump(base))
    root = tmp_path / "validation"
    plan, descriptors = validation.prepare_validation(config_path, root)
    assert len(descriptors) == 8
    assert plan["first_cell_sizing_reynolds"] == reynolds_bounds[1]
    assert validation.assess_results(plan, {})["first_cell_sizing_reynolds"] == reynolds_bounds[1]
    assert plan["reference_rows"]["e387_medium"]["reynolds"] == 300289
    assert plan["reference_rows"]["e387_secondary"]["alpha_deg"] == 4.02
    assert plan["campaign_solver"]["case_timeout_seconds"] is None
    assert plan["effective_validation_caps"] == {
        "case_timeout_seconds": 7200., "refined_case_timeout_seconds": 14400., "max_iterations": 48000}
    assert validation.assess_results(plan, {})["effective_validation_caps"] == plan["effective_validation_caps"]
    assert plan["criteria"] == {
        "medium_fine_absolute": {"cl": .01, "cd": .0005, "cm": .002},
        "domain_absolute": {"cl": .01, "cd": .0005, "cm": .002},
        "reference_absolute": {"cl": .05, "cd": .002},
        "naca_zero_absolute": {"cl": .005, "cm": .002}, "naca_positive_cl_min": 0.,
        "all_studies_require_qc_and_extraction": True,
        "coarse_grid_and_tu_coefficient_deltas_are_informational": True,
    }
    first_heights = []
    for descriptor in descriptors:
        config = descriptor["config"]
        metadata = json.loads((Path(descriptor["case_dir"]) / "case.json").read_text())
        assert metadata["pressure_Pa"] == pytest.approx(101325., abs=1e-7)
        assert metadata["chord_m"] == .3048
        assert metadata["temperature_K"] == 288.15
        assert metadata["reynolds"] == descriptor["study"]["reynolds"]
        assert metadata["alpha_deg"] == descriptor["study"]["alpha_deg"]
        assert metadata["turbulence_intensity"] == descriptor["study"]["turbulence_intensity"]
        assert config["sampling"]["reynolds"] == reynolds_bounds
        expected_timeout = 14400 if descriptor["study"]["name"] == "e387_fine" else 7200
        assert config["solver"]["case_timeout_seconds"] == expected_timeout
        assert config["validation"]["study_metadata"]["effective_caps"]["case_timeout_seconds"] == expected_timeout
        assert config["solver"]["max_iterations"] == 48000
        assert config["solver"]["purge_write"] == 0
        assert "purgeWrite      0;" in (Path(descriptor["case_dir"]) / "system/controlDict").read_text()
        assert config["postprocess"]["store_raw_openfoam_case"] is True
        mesh = Path(config["project"]["root"]) / "meshes" / descriptor["airfoil_id"]
        first_heights.append(json.loads((mesh / "mesh_parameters.json").read_text())["target_first_cell_height_m"])
    assert max(first_heights) == pytest.approx(min(first_heights), rel=1e-12)
    assert first_heights[0] == pytest.approx(
        2.8686311260573352e-6 * (reynolds_bounds[1] / 1e6) ** (-13 / 14), rel=1e-12)
    assert descriptors[0]["config"]["mesh"]["radial_cells"] == 140
    assert descriptors[2]["config"]["mesh"]["radial_cells"] == 196
    for i, expected in enumerate(((118, 126, 202), (168, 180, 288), (235, 252, 403))):
        mesh = descriptors[i]["config"]["mesh"]
        assert (mesh["surface_cells_upper_le"], mesh["surface_cells_upper_te"], mesh["wake_cells"]) == expected
        assert mesh["surface_cells_upper_le"] == mesh["surface_cells_lower_le"]
        assert mesh["surface_cells_upper_te"] == mesh["surface_cells_lower_te"]
    assert descriptors[3]["config"]["mesh"]["domain_downstream_chords"] == 55
    domain_config = descriptors[3]["config"]
    assert domain_config["mesh"]["radial_cells"] == 144
    assert domain_config["mesh"]["wake_cells"] == 318
    assert domain_config["mesh"]["wake_grading"] == pytest.approx(27.294308143405082, rel=1e-12)
    matching = domain_config["validation"]["study_metadata"]["domain_enlargement"]
    assert matching == plan["domain_enlargement"]
    assert matching["radial"]["target_first_cell_height_m"] == pytest.approx(first_heights[0], rel=1e-12)
    mesh = Path(domain_config["project"]["root"]) / "meshes" / descriptors[3]["airfoil_id"]
    mesh_parameters = json.loads((mesh / "mesh_parameters.json").read_text())
    assert matching["radial"]["enlarged_cell_expansion_ratio"] == mesh_parameters["radial_cell_expansion_ratio"]
    assert matching["radial"]["enlarged_overall_grading"] == mesh_parameters["radial_overall_grading"]
    replay, _ = validation.prepare_validation(config_path, root)
    assert replay["study_signature"] == plan["study_signature"]
    # A changed rendered dictionary cannot be silently reused under the same YAML.
    dictionary = Path(descriptors[0]["case_dir"]) / "system/fvSolution"
    dictionary.write_text(dictionary.read_text() + "\n// changed\n")
    with pytest.raises(ValueError, match="Rendered validation inputs changed"):
        validation.prepare_validation(config_path, root)


@pytest.mark.parametrize("domain_scale", [1., 2.])
@pytest.mark.parametrize("max_reynolds", [1e6, 1.5e6])
def test_domain_extension_preserves_first_width_and_near_grid_distribution(tmp_path, domain_scale,
                                                                         max_reynolds):
    base = validation.load_config(CONFIG)
    base["sampling"]["reynolds"][1] = max_reynolds
    for key in ("domain_upstream_chords", "domain_normal_chords", "domain_downstream_chords"):
        base["mesh"][key] *= domain_scale
    medium = validation.study_config(base, tmp_path, validation.prescribed_studies()[1], tmp_path)
    domain = validation.study_config(base, tmp_path, validation.prescribed_studies()[3], tmp_path)
    metadata = domain["validation"]["study_metadata"]["domain_enlargement"]
    assert domain["mesh"]["domain_upstream_chords"] == 35 * domain_scale
    assert domain["mesh"]["domain_normal_chords"] == 35 * domain_scale
    assert domain["mesh"]["domain_downstream_chords"] == 55 * domain_scale
    assert medium["mesh"]["radial_cells"] == base["mesh"]["radial_cells"]
    assert medium["mesh"]["wake_grading"] == base["mesh"]["wake_grading"]
    for label in ("radial", "wake"):
        grid = metadata[label]
        assert grid["enlarged_cells"] == round(grid["continuous_enlarged_cells"])
        assert grid["enlarged_first_width_m"] == pytest.approx(grid["baseline_first_width_m"], rel=1e-11)
        # Independently reconstruct the series from OpenFOAM's total grading.
        n = grid["enlarged_cells"]
        g = grid["enlarged_overall_grading"] ** (1 / (n - 1))
        widths = grid["enlarged_first_width_m"] * g ** np.arange(n)
        assert widths.sum() == pytest.approx(grid["enlarged_length_m"], rel=1e-11)
        assert g == pytest.approx(grid["baseline_cell_expansion_ratio"], rel=.001)
        # The same-index near-body/wake spacings remain close after rounding.
        index = 39 if label == "radial" else 199
        assert (g / grid["baseline_cell_expansion_ratio"]) ** index == pytest.approx(1., abs=.03)
    assert domain["sampling"] == medium["sampling"]
    assert domain["solver"] == medium["solver"]


def test_configurable_validation_caps_and_enlargement_do_not_change_campaign(tmp_path):
    base = validation.load_config(CONFIG)
    base.pop("validation", None)  # Exercise defaults before adding explicit overrides.
    base["solver"].update(case_timeout_seconds=7200, max_iterations=24000)
    untouched = deepcopy(base)
    study = validation.prescribed_studies()[3]
    inherited = validation.study_config(base, tmp_path, study, tmp_path)
    assert inherited["solver"]["case_timeout_seconds"] == 3600
    assert inherited["solver"]["max_iterations"] == 24000
    assert base == untouched
    base["validation"] = {"case_timeout_seconds": 5400, "max_iterations": 32000,
                          "domain_upstream_factor": 2., "domain_normal_factor": 1.6,
                          "domain_downstream_factor": 1.5}
    changed = validation.study_config(base, tmp_path, study, tmp_path)
    assert changed["solver"]["case_timeout_seconds"] == 5400
    assert changed["solver"]["max_iterations"] == 32000
    assert changed["solver"]["residual_control"] == base["solver"]["residual_control"]
    assert changed["mesh"]["domain_upstream_chords"] == 50
    assert changed["mesh"]["domain_normal_chords"] == 40
    assert changed["mesh"]["domain_downstream_chords"] == 60
    radial = changed["validation"]["study_metadata"]["domain_enlargement"]["radial"]
    assert radial["enlarged_length_m"] == pytest.approx(50 * .3048)
    assert changed["validation"]["study_metadata"]["effective_caps"] == {
        "case_timeout_seconds": 5400., "max_iterations": 32000}


def test_optional_matched_domain_pair_is_explicit_and_signed(tmp_path, monkeypatch):
    monkeypatch.setattr("ao_abupt.campaign._cfd_source_hashes", lambda: {"fixture": "stable"})
    base = yaml.safe_load(CONFIG.read_text())
    base["mesh"].update(surface_cells_upper_le=100, surface_cells_lower_le=100,
                        surface_cells_upper_te=200, surface_cells_lower_te=200,
                        radial_cells=140, wake_cells=250, wake_grading=20)
    assert len(validation.prescribed_studies()) == 8
    base["validation"]["domain_surface_le_cells"] = 140
    config_path = tmp_path / "candidate.yaml"
    config_path.write_text(yaml.safe_dump(base))
    plan, descriptors = validation.prepare_validation(config_path, tmp_path / "validation")
    assert len(descriptors) == 9
    assert len({d["study"]["name"] for d in descriptors}) == 9
    pair = plan["domain_comparison"]
    assert pair == {
        "baseline": "e387_domain_baseline", "enlarged": "e387_domain",
        "surface_le_cells": 140, "campaign_bridge": "e387_medium",
        "bridge_absolute": validation.MESH_TOLERANCES, "bridge_required": True,
        "direct_campaign_domain_absolute": validation.MESH_TOLERANCES,
        "direct_campaign_domain_required": True,
    }
    configs = {d["study"]["name"]: d["config"] for d in descriptors}
    medium, baseline, domain = (configs[n] for n in ("e387_medium", "e387_domain_baseline", "e387_domain"))
    assert medium["mesh"]["surface_cells_upper_le"] == 100
    assert configs["e387_fine"]["mesh"]["surface_cells_upper_te"] == 280
    assert configs["naca0012_positive"]["mesh"]["surface_cells_upper_le"] == 100
    for key in ("surface_cells_upper_le", "surface_cells_lower_le"):
        assert baseline["mesh"][key] == domain["mesh"][key] == 140
    for key in ("surface_cells_upper_te", "surface_cells_lower_te", "leading_surface_grading",
                "leading_farfield_grading", "trailing_grading", "target_y_plus", "first_cell_safety_factor"):
        assert baseline["mesh"][key] == domain["mesh"][key] == medium["mesh"][key]
    assert baseline["mesh"]["domain_normal_chords"] == 25
    assert domain["mesh"]["domain_normal_chords"] == 35
    assert baseline["mesh"]["radial_cells"] == 140
    assert domain["mesh"]["radial_cells"] == 144
    assert baseline["mesh"]["wake_cells"] == 250
    assert domain["mesh"]["wake_cells"] == 276
    assert baseline["solver"] == domain["solver"] == medium["solver"]
    assert baseline["sampling"] == domain["sampling"] == medium["sampling"]
    assert "matched_domain_pair" not in medium["validation"]["study_metadata"]
    assert baseline["validation"]["study_metadata"]["matched_domain_pair"]["surface_le_cells"] == 140
    assert [s["name"] for s in plan["studies"] if "surface_le_cells" in s] == [
        "e387_domain_baseline", "e387_domain"]
    replay, _ = validation.prepare_validation(config_path, tmp_path / "validation")
    assert replay["study_signature"] == plan["study_signature"]
    base["validation"]["domain_surface_le_cells"] = 141
    config_path.write_text(yaml.safe_dump(base))
    with pytest.raises(ValueError, match="use a new validation root"):
        validation.prepare_validation(config_path, tmp_path / "validation")


def test_matched_domain_gate_requires_qc_bridge_pair_and_direct_difference():
    plan, results = gate_fixture()
    plan["studies"] = validation.prescribed_studies(140)
    plan["domain_comparison"] = {
        "baseline": "e387_domain_baseline", "enlarged": "e387_domain",
        "campaign_bridge": "e387_medium", "surface_le_cells": 140,
        "bridge_absolute": validation.MESH_TOLERANCES, "bridge_required": True,
        "direct_campaign_domain_absolute": validation.MESH_TOLERANCES,
        "direct_campaign_domain_required": True,
    }
    results["e387_domain_baseline"] = deepcopy(results["e387_medium"])
    report = validation.assess_results(plan, results)
    assert report["pilot_accepted"]
    assert report["domain_comparison"] == plan["domain_comparison"]
    check_names = ("domain_baseline_bridge", "domain", "domain_from_campaign_medium")
    for name in check_names:
        check = next(c for c in report["checks"] if c["name"] == name)
        assert check["required"] and check["tolerances"] == validation.MESH_TOLERANCES
    changed = deepcopy(results)
    changed["e387_domain_baseline"]["qc"]["passed"] = False
    assert not validation.assess_results(plan, changed)["pilot_accepted"]
    # Each adjacent difference can pass while their cumulative difference fails.
    changed = deepcopy(results)
    changed["e387_domain_baseline"]["coefficients"]["cd"] += .0004
    changed["e387_domain"]["coefficients"]["cd"] += .0008
    report = validation.assess_results(plan, changed)
    checks = {c["name"]: c for c in report["checks"]}
    assert checks["domain_baseline_bridge"]["passed"] and checks["domain"]["passed"]
    assert not checks["domain_from_campaign_medium"]["passed"] and not report["pilot_accepted"]
    # Opposite mesh effects must not cancel into a small direct comparison.
    for baseline_delta, domain_delta, failing_check in [(.0006, 0., "domain_baseline_bridge"),
                                                      (-.0004, .0004, "domain")]:
        changed = deepcopy(results)
        changed["e387_domain_baseline"]["coefficients"]["cd"] += baseline_delta
        changed["e387_domain"]["coefficients"]["cd"] += domain_delta
        report = validation.assess_results(plan, changed)
        checks = {c["name"]: c for c in report["checks"]}
        assert checks["domain_from_campaign_medium"]["passed"]
        assert not checks[failing_check]["passed"] and not report["pilot_accepted"]


@pytest.mark.parametrize("value", [None, True, 0, 3, 80.5, math.nan, math.inf])
def test_domain_le_override_requires_valid_refining_integer(tmp_path, value):
    base = validation.load_config(CONFIG)
    base["validation"]["domain_surface_le_cells"] = value
    with pytest.raises(ValueError, match="validation.domain_surface_le_cells"):
        validation.study_config(base, tmp_path, validation.prescribed_studies()[3], tmp_path)


def test_domain_pair_descriptor_cannot_silently_override_configuration(tmp_path):
    base = validation.load_config(CONFIG)
    with pytest.raises(ValueError, match="must match validation.domain_surface_le_cells"):
        validation.study_config(base, tmp_path, validation.prescribed_studies(140)[3], tmp_path)


@pytest.mark.parametrize(("section", "key", "value"), [
    ("validation", "case_timeout_seconds", None),
    ("validation", "case_timeout_seconds", 0),
    ("validation", "case_timeout_seconds", math.inf),
    ("validation", "case_timeout_seconds", True),
    ("validation", "refined_case_timeout_seconds", 0),
    ("validation", "refined_case_timeout_seconds", -1),
    ("validation", "refined_case_timeout_seconds", math.inf),
    ("validation", "refined_case_timeout_seconds", True),
    ("validation", "refined_case_timeout_seconds", None),
    ("validation", "max_iterations", -1),
    ("validation", "max_iterations", 4.5),
    ("validation", "max_iterations", math.nan),
    ("validation", "domain_upstream_factor", 1),
    ("validation", "domain_normal_factor", -.5),
    ("validation", "domain_downstream_factor", math.inf),
    ("mesh", "domain_upstream_chords", 0),
    ("mesh", "domain_normal_chords", math.nan),
    ("mesh", "domain_downstream_chords", 1),
    ("mesh", "radial_cells", 3),
    ("mesh", "wake_cells", 20.5),
    ("mesh", "wake_grading", 0),
    ("mesh", "target_y_plus", -1),
    ("mesh", "first_cell_safety_factor", math.inf),
])
def test_invalid_validation_inputs_rejected_before_rendering(tmp_path, monkeypatch, section, key, value):
    base = yaml.safe_load(CONFIG.read_text())
    base.setdefault(section, {})[key] = value
    config = tmp_path / "invalid.yaml"
    config.write_text(yaml.safe_dump(base))
    root = tmp_path / "validation"
    monkeypatch.setattr(validation, "prepare_airfoils", lambda _: pytest.fail("must reject before preparing"))
    with pytest.raises(ValueError):
        validation.prepare_validation(config, root)
    assert not root.exists()


def test_caps_or_source_change_rejected_before_reusing_inputs(tmp_path, monkeypatch):
    config = tmp_path / "caps.yaml"
    base = yaml.safe_load(CONFIG.read_text())
    base["validation"] = {"case_timeout_seconds": 4500, "max_iterations": 22000}
    config.write_text(yaml.safe_dump(base))
    root = tmp_path / "validation"
    monkeypatch.setattr("ao_abupt.campaign._cfd_source_hashes", lambda: {"fixture": "initial"})
    plan, descriptors = validation.prepare_validation(config, root)
    assert plan["effective_validation_caps"] == {"case_timeout_seconds": 4500., "max_iterations": 22000}
    assert plan["case_timeout_seconds"] == 4500 and plan["max_iterations"] == 22000
    assert all(d["config"]["solver"]["max_iterations"] == 22000 for d in descriptors)
    receipt = (root / "study_plan.json").read_bytes()
    monkeypatch.setattr(validation, "prepare_airfoils", lambda _: pytest.fail("must reject before preparing"))
    base["validation"]["max_iterations"] = 22001
    config.write_text(yaml.safe_dump(base))
    with pytest.raises(ValueError, match="use a new validation root"):
        validation.prepare_validation(config, root)
    assert (root / "study_plan.json").read_bytes() == receipt
    base["validation"]["max_iterations"] = 22000
    config.write_text(yaml.safe_dump(base))
    monkeypatch.setattr("ao_abupt.campaign._cfd_source_hashes", lambda: {"fixture": "changed"})
    with pytest.raises(ValueError, match="use a new validation root"):
        validation.prepare_validation(config, root)
    assert (root / "study_plan.json").read_bytes() == receipt


def test_configuration_change_requires_fresh_root(tmp_path, monkeypatch):
    root = tmp_path / "validation"
    root.mkdir()
    (root / "study_plan.json").write_text(json.dumps({"study_signature": "different"}))
    monkeypatch.setattr(validation, "prepare_airfoils", lambda _: pytest.fail("must reject before preparing"))
    with pytest.raises(ValueError, match="use a new validation root"):
        validation.prepare_validation(CONFIG, root)


def test_validation_sample_requires_matching_turbulence_model(tmp_path):
    path = tmp_path / "sample.npz"
    fields = {key: np.array(value) for key, value in
              validation._fidelity("incompressible_steady_rans", "kOmegaSSTLM").items()}
    fields.update(qc_passed=np.array(True), flow_convention=np.array(validation.FLOW_CONVENTION),
                  coefficients=np.array([.817, .0105, -.02]))
    np.savez_compressed(path, **fields)
    assert validation._verify_npz(path, "incompressible_steady_rans", "kOmegaSSTLM")["cl"] == .817
    with pytest.raises(ValueError, match="turbulence_model"):
        validation._verify_npz(path, "incompressible_steady_rans", "kOmegaSST")
    fields.pop("turbulence_model")
    np.savez_compressed(path, **fields)
    with pytest.raises(ValueError, match="turbulence_model"):
        validation._verify_npz(path, "incompressible_steady_rans", "kOmegaSSTLM")


def test_sigterm_stops_submission_and_never_accepts_gate(tmp_path, monkeypatch):
    plan, _ = gate_fixture()
    descriptors = [{"study": study} for study in plan["studies"]]
    monkeypatch.setattr(validation, "prepare_validation", lambda *args: (plan, descriptors))
    monkeypatch.setattr(validation, "_screen_meshes", lambda *_: {
        row["name"]: {"status": "passed"} for row in plan["studies"]})
    monkeypatch.setenv("WM_PROJECT_VERSION", "v2512")
    started = []

    def interrupted_study(descriptor, stopped):
        started.append(descriptor["study"]["name"])
        os.kill(os.getpid(), signal.SIGTERM)
        deadline = time.monotonic() + 2
        while not stopped() and time.monotonic() < deadline:
            time.sleep(.001)
        return {"name": descriptor["study"]["name"], "status": "stopped"}

    monkeypatch.setattr(validation, "_execute_study", interrupted_study)
    report = validation.run_validation(str(CONFIG), str(tmp_path), jobs=2)
    assert report["status"] == "stopped"
    assert report["pilot_accepted"] is False
    assert 1 <= len(started) <= 2
    assert json.loads((tmp_path / "validation_gate.json").read_text())["pilot_accepted"] is False


def test_wake_prescreen_catches_both_oversized_grids():
    cfg = validation.load_config(CONFIG)
    estimates = validation.validation_mesh_estimates(cfg)
    assert len(estimates) == 8
    assert estimates["e387_coarse"] == pytest.approx(93957, abs=1)
    assert estimates["e387_domain"] == pytest.approx(90023, abs=1)
    cfg["mesh"].update(wake_cells=288, wake_grading=10)
    estimates = validation.validation_mesh_estimates(cfg)
    assert estimates["e387_coarse"] == pytest.approx(76324, abs=1)
    assert estimates["e387_domain"] == pytest.approx(72149, abs=1)
    cfg["mesh"].update(wake_cells=240, wake_grading=10)
    estimates = validation.validation_mesh_estimates(cfg)
    assert estimates["e387_coarse"] == pytest.approx(91733, abs=1)
    assert estimates["e387_domain"] == pytest.approx(86474, abs=1)
    cfg["mesh"].update(wake_cells=200, wake_grading=20)
    with pytest.raises(ValueError, match="e387_coarse.*e387_domain"):
        validation.validation_mesh_estimates(cfg)


def test_preparation_and_missing_environment_preserve_previous_decision(tmp_path, monkeypatch):
    root = tmp_path / "configured"
    gate_path = root / "validation_gate.json"
    config_path = tmp_path / "pilot.yaml"
    cfg = yaml.safe_load(CONFIG.read_text())
    cfg["campaign"]["validation_gate"] = str(gate_path)
    config_path.write_text(yaml.safe_dump(cfg))
    first = validation.run_validation(str(config_path), prepare_only=True)
    assert first["status"] == "prepared" and json.loads(gate_path.read_text()) == first
    gate_path.write_text(json.dumps(dict(first, status="failed", reason="previous decision")))
    saved = gate_path.read_bytes()
    preview = validation.run_validation(str(config_path), prepare_only=True)
    assert not preview["pilot_accepted"] and gate_path.read_bytes() == saved
    monkeypatch.delenv("WM_PROJECT_VERSION", raising=False)
    with pytest.raises(RuntimeError, match="environment.sh"):
        validation.run_validation(str(config_path))
    assert gate_path.read_bytes() == saved


def test_mesh_failure_blocks_all_solvers(tmp_path, monkeypatch):
    monkeypatch.setenv("WM_PROJECT_VERSION", "v2512")
    plan, _ = gate_fixture()
    descriptors = [{"study": study} for study in plan["studies"]]
    monkeypatch.setattr(validation, "prepare_validation", lambda *args: (plan, descriptors))
    screen = {row["name"]: {"status": "passed"} for row in plan["studies"]}
    screen["naca0012_positive"] = {"status": "failed", "error": "mesh"}
    monkeypatch.setattr(validation, "_screen_meshes", lambda *_: screen)
    monkeypatch.setattr(validation, "_execute_study", lambda *_: pytest.fail("CFD launched despite failed grid"))
    report = validation.run_validation(str(CONFIG), str(tmp_path), jobs=3)
    assert report["status"] == "failed" and not report["pilot_accepted"]
    assert json.loads((tmp_path / "mesh_screen.json").read_text())["studies"] == screen


def test_resumed_study_rejects_foreign_metadata_and_disagreement_with_npz(tmp_path):
    _, studies = validation.prepare_validation(CONFIG, tmp_path)
    descriptor = studies[0]
    case = Path(descriptor["case_dir"])
    root = case.parents[1]
    target = root / "results" / f"{case.name}.npz"
    fidelity = validation._fidelity("incompressible_steady_rans", "kOmegaSSTLM")
    np.savez(target, **fidelity, qc_passed=True, flow_convention=validation.FLOW_CONVENTION,
             coefficients=np.array([.5, .01, -.02]))
    saved = {"name": descriptor["study"]["name"], "status": "accepted",
             "study_signature": descriptor["study_signature"],
             "configuration_sha256": descriptor["configuration_sha256"],
             "coefficients": {"cl": .5, "cd": .01, "cm": -.02}, "result_path": str(target),
             "artifact_sha256": {str(target.relative_to(root)): validation.sha256_file(target)}}
    for field, value, reason in [
        ("coefficients", {**saved["coefficients"], "cl": .9}, "coefficients"),
        ("configuration_sha256", "different", "configuration_sha256"),
        ("name", "e387_medium", "different name"), ("study_signature", "other", "study_signature"),
        ("result_path", str(root / "other.npz"), "result path"),
        ("artifact_sha256", {}, "artifact|No such file"),
    ]:
        (root / "study_result.json").write_text(json.dumps({**saved, field: value}))
        with pytest.raises((ValueError, FileNotFoundError), match=reason):
            validation._execute_study(descriptor, lambda: False)


def test_boolean_flag_alone_cannot_admit_campaign(tmp_path):
    with pytest.raises(RuntimeError, match="matching completed study plan"):
        validation.verify_validation_gate(CONFIG, tmp_path / "validation_gate.json",
                                          {"status": "passed", "pilot_accepted": True})


def test_campaign_rebuilds_gate_from_all_stored_studies(tmp_path, monkeypatch):
    """Synthetic evidence in a temporary root exercises both cache readers, without CFD."""
    from ao_abupt.dataset import CONDITION_COLUMNS, IDENTITY_COLUMNS

    plan, descriptors = validation.prepare_validation(CONFIG, tmp_path)
    _, examples = gate_fixture()
    monkeypatch.setattr(validation, "_run_one", lambda *_args, **_kw: {"qc": {"passed": True}})
    results = {}
    for d in descriptors:
        paths = validation.project_paths(d["config"])
        case = Path(d["case_dir"])
        row = json.loads((case / "case.json").read_text())
        mesh = paths["meshes"] / d["airfoil_id"]
        poly = mesh / "constant/polyMesh"
        poly.mkdir()
        for name in ("points", "faces", "owner", "neighbour", "boundary"):
            (poly / name).write_text("test")
        mesh_parameters = {"check_mesh_accepted": True, "poly_mesh_sha256": validation._mesh_files(mesh)}
        (mesh / "mesh_parameters.json").write_text(json.dumps(mesh_parameters))
        (mesh / "log.checkMesh").write_text("test")
        (case / "qc.json").write_text(json.dumps({"passed": True}))
        name = d["study"]["name"]
        reference = examples[name]["coefficients"]

        def extract(_case, target, config, row=row, reference=reference):
            with np.load(Path(row["airfoil_dir"]) / "geometry.npz") as airfoil:
                geometry = airfoil["contour"]
                cst = airfoil["cst_vector"]
            fidelity = validation._fidelity(config["solver"]["family"], config["solver"]["turbulence_model"])
            np.savez(target, **fidelity, **{key: row[key] for key in IDENTITY_COLUMNS},
                     qc_passed=True, flow_convention=validation.FLOW_CONVENTION,
                     physical_condition=[row[key] for key in CONDITION_COLUMNS],
                     condition=[row[key] for key in ("log10_reynolds", "mach", "sin_alpha", "cos_alpha",
                                                       "log10_turbulence_intensity")],
                     coefficients=np.array([reference[key] for key in ("cl", "cd", "cm")], dtype=np.float32),
                     geometry_xy=geometry, cst_vector=cst, surface_xy=geometry, volume_xy=geometry,
                     surface_normal=geometry, surface_ds_over_c=np.ones(len(geometry)),
                     surface_cp=np.zeros(len(geometry)), surface_ctau=geometry, volume_velocity=geometry,
                     volume_cp=np.zeros(len(geometry)), volume_vorticity=np.zeros(len(geometry)))
            report = {**fidelity, "result_path": str(target), "result_sha256": validation.sha256_file(target),
                      "case_id": row["case_id"], "airfoil_id": row["airfoil_id"], "qc_passed": True,
                      "reference_coefficients": reference}
            target.with_suffix(".json").write_text(json.dumps(report))
            return report

        monkeypatch.setattr(validation, "extract_case", extract)
        results[name] = validation._execute_study(d, lambda: False)
        assert results[name]["status"] == "accepted", results[name]
        assert validation._saved_study(d) == results[name]
    gate = dict(validation.assess_results(plan, results), status="passed")
    path = tmp_path / "validation_gate.json"
    path.write_text(json.dumps(gate))
    validation.verify_validation_gate(CONFIG, path, gate)
    gate["results"]["e387_medium"]["coefficients"]["cl"] = 0.9
    with pytest.raises(RuntimeError, match="disagrees"):
        validation.verify_validation_gate(CONFIG, path, gate)
    (poly / "points").write_text("unexpected change")
    with pytest.raises(ValueError, match="mesh evidence"):
        validation._saved_study(descriptors[-1])


def test_coarse_radial_floor_is_signed_and_cannot_skip_qc(tmp_path):
    base = yaml.safe_load(CONFIG.read_text())
    base["mesh"].update(surface_cells_upper_le=140, surface_cells_lower_le=140,
                        surface_cells_upper_te=150, surface_cells_lower_te=150,
                        trailing_grading=2.56, radial_cells=140, wake_cells=240, wake_grading=10)
    options = base.setdefault("validation", {})
    options.pop("coarse_min_radial_cells", None)
    config_path = tmp_path / "controlled.yaml"
    config_path.write_text(yaml.safe_dump(base))
    uniform, studies_a = validation.prepare_validation(config_path, tmp_path / "uniform")
    assert "grid_refinement_policy" not in uniform
    options["coarse_min_radial_cells"] = 140
    config_path.write_text(yaml.safe_dump(base))
    with pytest.raises(ValueError, match="new validation root"):
        validation.prepare_validation(config_path, tmp_path / "uniform")
    adjusted, studies_b = validation.prepare_validation(config_path, tmp_path / "floor")
    assert adjusted["study_signature"] != uniform["study_signature"]
    assert adjusted["criteria"] == uniform["criteria"]
    assert adjusted["studies"] == uniform["studies"]
    assert adjusted["domain_enlargement"] == uniform["domain_enlargement"]
    policy = adjusted["grid_refinement_policy"]
    assert policy["coarse_min_radial_cells"] == 140 and policy["anisotropic"]
    assert policy["nominal_radial_cells"] == 98

    def grid(descriptor):
        root = Path(descriptor["config"]["project"]["root"])
        directory = root / "meshes" / descriptor["airfoil_id"]
        return json.loads((directory / "mesh_parameters.json").read_text())

    for first, second in zip(studies_a, studies_b, strict=True):
        a, b = first["config"], second["config"]
        assert a["solver"] == b["solver"]
        assert a["sampling"] == b["sampling"]
        metadata = b["validation"]["study_metadata"]
        if second["study"]["name"] == "e387_coarse":
            assert metadata["grid_refinement_policy"] == policy
            assert policy["effective_counts"] == {k: b["mesh"][k] for k in validation.CELL_KEYS}
            assert a["mesh"]["radial_cells"] == 98
            assert b["mesh"] == dict(a["mesh"], radial_cells=140)
            old, new = grid(first), grid(second)
            assert old["target_first_cell_height_m"] == new["target_first_cell_height_m"]
            assert old["estimated_2d_cells"] == 72716
            assert new["estimated_2d_cells"] == 103880
        else:
            assert "grid_refinement_policy" not in metadata
            assert a["mesh"] == b["mesh"]
    _, results = gate_fixture()
    report = validation.assess_results(adjusted, results)
    assert report["pilot_accepted"] and report["grid_refinement_policy"] == policy
    results["e387_coarse"]["qc"]["passed"] = False
    assert not validation.assess_results(adjusted, results)["pilot_accepted"]


@pytest.mark.parametrize("floor", [False, None, float("inf"), 98.1, 3, 141])
def test_invalid_coarse_radial_floor_rejected(floor):
    cfg = validation.load_config(CONFIG)
    cfg["mesh"]["radial_cells"] = 140
    cfg.setdefault("validation", {})["coarse_min_radial_cells"] = floor
    with pytest.raises(ValueError, match="coarse_min_radial_cells"):
        validation.validation_mesh_estimates(cfg)


def test_refined_timeout_changes_only_refined_budgets_and_invalidates_plan(tmp_path):
    from ab_upt.verification import _grid_config

    cfg = yaml.safe_load(CONFIG.read_text())
    cfg["validation"].pop("refined_case_timeout_seconds", None)
    cfg["validation"]["case_timeout_seconds"] = 5300
    path = tmp_path / "workflow.yaml"
    path.write_text(yaml.safe_dump(cfg))
    plan, descriptors = validation.prepare_validation(path, tmp_path / "original")
    assert all(d["config"]["solver"]["case_timeout_seconds"] == 5300 for d in descriptors)
    assert _grid_config(cfg, tmp_path, False)["solver"]["case_timeout_seconds"] == 5300
    cfg["validation"]["refined_case_timeout_seconds"] = 10600
    path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match="changed"):
        validation.prepare_validation(path, tmp_path / "original")
    new_plan, studies = validation.prepare_validation(path, tmp_path / "revised")
    assert new_plan["study_signature"] != plan["study_signature"]
    assert new_plan["criteria"] == plan["criteria"]
    assert new_plan["campaign_solver"] == plan["campaign_solver"]
    assert new_plan["campaign_mesh"] == plan["campaign_mesh"]
    for d in studies:
        timeout = 10600 if d["study"]["name"] == "e387_fine" else 5300
        assert d["config"]["solver"]["case_timeout_seconds"] == timeout
    for enlarge in (False, True):
        assert _grid_config(cfg, tmp_path, enlarge)["solver"]["case_timeout_seconds"] == 10600
    assert cfg["solver"]["case_timeout_seconds"] is None


@pytest.mark.parametrize("solver_timeout", [None, 300, 7200])
def test_validation_keeps_a_finite_default_without_explicit_caps(solver_timeout):
    cfg = validation.load_config(CONFIG)
    cfg.pop("validation")
    cfg["solver"]["case_timeout_seconds"] = solver_timeout
    settings = validation._validation_settings(cfg)
    assert settings["case_timeout_seconds"] == (300 if solver_timeout == 300 else 3600)
    assert settings["refined_case_timeout_seconds"] == settings["case_timeout_seconds"]
