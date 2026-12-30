"""Analytic lift polars make the incident-angle solution and its gradient checkable."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from ab_upt import optimization_example as example
from ab_upt.cst_torch import DifferentiableCSTAirfoil
from ab_upt.design_space import GeometryLimits, InfeasibleDesign, ShapeSupport, check_geometry
from ab_upt.mission import Mission, evaluate_mission
from ab_upt.optimization import optimize_mission, score_design, target_lift_gradient
from ao_abupt.config import load_config

ROOT = Path(__file__).resolve().parents[1]
VECTOR = [.15] * 8 + [-.15] * 8 + [0., 0.]
BOUNDS = {"min": [-1.] * 17 + [0.], "max": [1.] * 17 + [0.]}


@pytest.fixture
def mission():
    base = load_config(ROOT / "config/workflow.uav.yaml")
    settings = yaml.safe_load((ROOT / "config/mission.uav.yaml").read_text())
    return Mission.from_config(settings, base["sampling"], base["airfoils"])


def analytic(vector, conditions):
    alpha = torch.rad2deg(torch.atan2(conditions[:, 2], conditions[:, 3]))
    tu = 10 ** conditions[:, 4]
    cl = .1 * alpha + vector[0] - .12 - tu
    cd = .01 + .0004 * alpha**2 + tu + .01 * (vector[0] - .22)**2
    return torch.stack((cl, cd, -.04 * torch.ones_like(cl)), dim=1)


def test_physical_mission_maps_to_reference_chord_and_solves_each_tu(mission):
    states = mission.points[::3]
    assert [round(p.reynolds) for p in states] == [308071, 451837, 657217]
    assert [p.target_cl for p in states] == pytest.approx([.593, .2757, .1303], abs=.00005)
    assert states[0].mach == pytest.approx(4.5 / np.sqrt(1.4 * 287.05 * 288.15))
    vector = torch.tensor(VECTOR, dtype=torch.float64)
    report = score_design(analytic, vector, mission, BOUNDS)
    assert len(report["states"]) == 9
    expected_energy = 0
    for point, row in zip(mission.points, report["states"], strict=True):
        alpha = (point.target_cl - .03 + point.turbulence_intensity) / .1
        assert row["alpha_deg"] == pytest.approx(alpha, abs=1e-10)
        assert abs(row["lift_error"]) < 1e-10
        assert row["coefficient_std"] is None
        assert row["active"] is (point.turbulence_intensity == .005)
        if row["active"]:
            expected_energy += point.energy_weight * (.01 + .0004 * alpha**2 + .005 + .01 * .07**2)
    assert report["energy_j_per_m"] == pytest.approx(expected_energy)
    nominal = score_design(analytic, vector, replace(mission, objective="nominal"), BOUNDS)
    assert nominal["energy_j_per_m"] == pytest.approx(report["nominal_energy_j_per_m"])
    assert nominal["energy_j_per_m"] < report["energy_j_per_m"]


def test_fixed_lift_implicit_derivative_and_projected_best(mission):
    vector = torch.tensor(VECTOR, dtype=torch.float64, requires_grad=True)
    score = score_design(analytic, vector, mission, BOUNDS)
    gradient = target_lift_gradient(analytic, vector, mission, score)
    delta = torch.zeros_like(vector)
    delta[0] = 1.e-5
    energies = [score_design(analytic, vector + sign * delta, mission, BOUNDS)["energy_j_per_m"]
                for sign in (1., -1.)]
    assert gradient[0].item() == pytest.approx((energies[0] - energies[1]) / 2e-5, rel=1.e-6)
    assert torch.count_nonzero(gradient[1:]) == 0
    bounds = {**BOUNDS, "max": [.151] + [1.] * 16 + [0.]}
    result = optimize_mission(analytic, vector, mission, bounds, steps=2, learning_rate=.1)
    assert result["best"]["cst_vector"][0] == pytest.approx(.151)
    recomputed = score_design(analytic, vector.new_tensor(result["best"]["cst_vector"]), mission, bounds)
    assert result["history"][-1]["energy_j_per_m"] == recomputed["energy_j_per_m"]
    assert result["best"]["energy_j_per_m"] < score["energy_j_per_m"]
    assert not result["verified_by_cfd"]


@pytest.mark.parametrize("change,reason", [
    ("unreachable", "Unreachable lift"), ("stall", "Unreachable lift"), ("nan", "Nonfinite"),
    ("negative_drag", "Nonpositive drag"), ("moment", "Pitching moment"), ("shallow", "lift slope"),
])
def test_no_infeasible_mission_can_be_scored(mission, change, reason):
    def predict(raw):
        alpha = np.rad2deg(np.arctan2(raw[:, 2], raw[:, 3]))
        cl, cd, cm = .1 * alpha, .01 * np.ones_like(alpha), np.zeros_like(alpha)
        if change == "unreachable":
            cl[:] = .1
        elif change == "stall":
            cl *= -1
        elif change == "shallow":
            cl = mission.points[0].target_cl + .001 * alpha
        elif change == "nan":
            cl[0] = np.nan
        elif change == "moment":
            cm[:] = -.15
        else:
            cd[:] = -.001
        return np.column_stack([cl, cd, cm])

    with pytest.raises(InfeasibleDesign, match=reason):
        evaluate_mission(mission, predict)


def test_geometry_rejects_crossing_between_samples_and_degenerate_shapes():
    # Express (x - .503)^2 - 1e-8 in a degree-seven Bernstein basis.
    i = np.arange(8)
    gap = i * (i - 1) / 42 - 2 * .503 * i / 7 + .503**2 - 1e-8
    crossing = np.r_[gap / 2, -gap / 2, 0., 0.]
    with pytest.raises(InfeasibleDesign, match="cross"):
        check_geometry(crossing, bounds=BOUNDS)
    for limits, reason in [
        (GeometryLimits(min_spar_thickness_over_c=.15), "spar"),
        (GeometryLimits(min_le_radius_over_c=.02), "leading-edge"),
        (GeometryLimits(max_body_curvature_times_c=.1), "curvature"),
        (GeometryLimits(max_thickness_over_c=.08), "thickness"),
    ]:
        with pytest.raises(InfeasibleDesign, match=reason):
            check_geometry(VECTOR, limits)
    with pytest.raises(InfeasibleDesign, match="sharp"):
        check_geometry(VECTOR[:-1] + [.001])
    with pytest.raises(InfeasibleDesign, match="Camber"):
        check_geometry(VECTOR[:-2] + [3., 0.])


def test_infeasible_proposal_retains_start(mission):
    vector = torch.tensor(VECTOR)

    def moment_limit(design, raw):
        output = analytic(design, raw)
        output[:, 2] = torch.where(design[0] > .15, .2, .01)
        return output

    report = optimize_mission(moment_limit, vector, mission, BOUNDS, steps=3)
    assert report["best"] == report["initial"]
    assert report["stopping_reason"] == "no_feasible_improvement"
    assert "Pitching moment" in report["history"][-1]["rejected_trials"][0]


def test_ensemble_spread_and_shape_support(mission):
    def pair(design, raw):
        pred = analytic(design, raw)
        return torch.stack([pred, pred + pred.new_tensor([0., .002, 0.])])

    support = ShapeSupport([VECTOR, VECTOR, np.array(VECTOR) * 1.1], ["a", "a", "b"],
                           {"mean": [0.] * 18, "std": [1.] * 18})
    report = score_design(pair, torch.tensor(VECTOR), mission, BOUNDS, support)
    assert report["states"][0]["coefficient_std"]["cd"] == pytest.approx(.002 / np.sqrt(2))
    assert report["shape_support"]["unfamiliar_shape"] is False
    assert support.assess(np.zeros(18))["unfamiliar_shape"] is True


def test_legacy_one_step_reports_the_score_of_the_returned_shape(monkeypatch):
    def fake(_model, _layer, vector, *_args):
        return torch.stack([vector[0], vector.new_tensor(.01)])[None]

    monkeypatch.setattr(example, "evaluate_envelope", fake)
    sampling = {"volume_anchors": 5, "volume_queries": 7, "volume_box": [-3., 3., -1., 1.]}
    design, history = example.optimize_cst(
        torch.nn.Identity(), torch.tensor(VECTOR), torch.ones(1, 5), {"cst_vector": BOUNDS},
        sampling, 12, DifferentiableCSTAirfoil(), steps=1,
    )
    assert design[0].item() == pytest.approx(.152)
    assert history[-1] == pytest.approx(float(design[0]) / .01)


def test_cfd_sweep_resolves_the_target_without_surrogate_incidence(mission):
    from ab_upt.verification import MAX_REFINEMENTS, SCAN_POINTS, verify_polar

    def solve(alpha):
        return {"status": "accepted", "cl": .1 * alpha + .001 * alpha**2, "cd": .01, "cm": -.04}

    point = mission.points[0]
    result = verify_polar(point, mission, solve)
    assert result["feasible"]
    assert abs(result["solution"]["cl"] - point.target_cl) <= mission.lift_tolerance
    assert SCAN_POINTS < len(result["samples"]) <= SCAN_POINTS + MAX_REFINEMENTS
    assert [row["alpha_deg"] for row in result["samples"][:SCAN_POINTS]] == list(range(-4, 11, 2))
    bad = verify_polar(point, mission, lambda a: solve(a) if a != 4 else {"status": "failed"})
    assert not bad["feasible"] and bad["status"] == "incomplete_sweep"
    missed = verify_polar(point, mission, lambda a: dict(solve(a), cl=.01))
    assert missed["status"] == "no_increasing_bracket"
    moment = verify_polar(point, mission, lambda a: dict(solve(a), cm=.2))
    assert moment["status"] == "aerodynamic_constraints_failed"


def test_refined_domain_check_blocks_unreliable_finalists(mission):
    from ab_upt.verification import _assess

    state = {"feasible": True, "solution": {"cl": .5, "cd": .01, "cm": -.04}}
    altered = {"feasible": True, "solution": dict(state["solution"], cd=.012)}
    result = _assess({"name": "baseline"}, mission, {"refined": [state], "enlarged": [altered]})
    assert not result["verified"] and result["reason"] == "domain_sensitivity"


def test_mission_rejects_extrapolation_and_weaker_geometry_limits():
    workflow = load_config(ROOT / "config/workflow.uav.yaml")
    settings = yaml.safe_load((ROOT / "config/mission.uav.yaml").read_text())
    settings["phases"][2]["speed_m_s"] = 200.
    with pytest.raises(ValueError, match="outside"):
        Mission.from_config(settings, workflow["sampling"])
    settings["phases"][2]["speed_m_s"] = 32.
    settings["geometry"]["max_thickness_over_c"] = .25
    with pytest.raises(ValueError, match="training envelope"):
        Mission.from_config(settings, workflow["sampling"], workflow["airfoils"])


def test_cfd_polar_rejects_bad_coefficients_and_flat_final_bracket(mission):
    from ab_upt.verification import verify_polar

    point = mission.points[0]
    with pytest.raises(ValueError, match="Nonfinite"):
        verify_polar(point, mission, lambda _: {"status": "accepted", "cl": .5, "cd": np.nan, "cm": 0.})

    def flat_at_crossing(alpha):
        cl = point.target_cl + (alpha - 1) * (.0002 if alpha <= 1 else .05)
        return {"status": "accepted", "cl": cl, "cd": .01, "cm": -.04}

    result = verify_polar(point, mission, flat_at_crossing)
    assert not result["feasible"] and result["status"] == "insufficient_lift_slope"


def test_verification_reports_only_measured_paired_improvements():
    from ab_upt.verification import _paired_improvements

    designs = [{"method": "full"}] * 2 + [{"method": "coefficient_mlp"}] * 2
    initial = {"name": "start", "verified": True, "energy_j_per_m": 80000.}
    final = {"name": "best", "verified": True, "energy_j_per_m": 76000.}
    first, second = _paired_improvements(designs, [initial, final, initial, dict(final, verified=False)])
    assert first["verified"] and first["reduction_j_per_m"] == 4000 and first["reduction_percent"] == 5
    assert not second["verified"] and second["reduction_j_per_m"] is second["reduction_percent"] is None
