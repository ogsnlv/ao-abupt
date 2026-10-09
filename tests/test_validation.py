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

from aerofoam_upt import validation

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
    monkeypatch.setattr("aerofoam_upt.campaign._cfd_source_hashes", lambda: {"fixture": "stable"})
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
    assert plan["effective_validation_caps"] == {"case_timeout_seconds": 7200., "max_iterations": 48000}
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
        assert config["solver"]["case_timeout_seconds"] == 7200
        assert config["solver"]["max_iterations"] == 48000
        assert config["solver"]["purge_write"] == 0
        assert "purgeWrite      0;" in (Path(descriptor["case_dir"]) / "system/controlDict").read_text()
        assert config["postprocess"]["store_raw_openfoam_case"] is True
        mesh = Path(config["project"]["root"]) / "meshes" / descriptor["airfoil_id"]
        first_heights.append(json.loads((mesh / "mesh_parameters.json").read_text())["target_first_cell_height_m"])
    assert max(first_heights) == pytest.approx(min(first_heights), rel=1e-12)
    assert first_heights[0] == pytest.approx(
        2.8686311260573352e-6 * (reynolds_bounds[1] / 1e6) ** (-13 / 14), rel=1e-12)
    assert descriptors[0]["config"]["mesh"]["radial_cells"] == 70
    assert descriptors[2]["config"]["mesh"]["radial_cells"] == 140
    assert descriptors[3]["config"]["mesh"]["domain_downstream_chords"] == 55
    domain_config = descriptors[3]["config"]
    assert domain_config["mesh"]["radial_cells"] == 103
    assert domain_config["mesh"]["wake_cells"] == 221
    assert domain_config["mesh"]["wake_grading"] == pytest.approx(27.26368706957519, rel=1e-12)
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
    monkeypatch.setattr("aerofoam_upt.campaign._cfd_source_hashes", lambda: {"fixture": "stable"})
    base = yaml.safe_load(CONFIG.read_text())
    base["mesh"].update(surface_cells_upper_le=100, surface_cells_lower_le=100,
                        surface_cells_upper_te=200, surface_cells_lower_te=200,
                        radial_cells=140, wake_cells=250)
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
    ("validation", "case_timeout_seconds", 0),
    ("validation", "case_timeout_seconds", math.inf),
    ("validation", "case_timeout_seconds", True),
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
    monkeypatch.setattr("aerofoam_upt.campaign._cfd_source_hashes", lambda: {"fixture": "initial"})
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
    monkeypatch.setattr("aerofoam_upt.campaign._cfd_source_hashes", lambda: {"fixture": "changed"})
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
