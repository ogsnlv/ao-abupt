"""Regress the dictionary used by the accepted omega-update intervention."""
from copy import deepcopy
from pathlib import Path

import pytest

from aerofoam_upt.case import _fv_solution


def measured_configuration():
    return {"solver": {
        "family": "incompressible_steady_rans", "simple_consistent": False,
        "linear_tolerance": 1e-8, "linear_rel_tol": 0,
        "pressure_smoother": "DICGaussSeidel", "n_non_orthogonal_correctors": 1,
        "relaxation_factors": {"p": .3, "U": .3, "turbulence": .3},
        "residual_control": {"p": 1e-6, "U": 2e-6, "k": 1e-5,
                             "omega": 1e-5, "ReThetat": 1e-5, "gammaInt": 1e-5},
        "omega_min_iterations": 1,
    }}


def test_omega_override_matches_accepted_naca_dictionary():
    expected = (Path(__file__).parent / "fixtures/fvSolution.naca_omega_miniter").read_text()
    assert _fv_solution(measured_configuration(), True) == expected
    baseline = measured_configuration()
    baseline["solver"].pop("omega_min_iterations")
    original = _fv_solution(baseline, True)
    baseline["solver"]["omega_min_iterations"] = 0
    assert _fv_solution(baseline, True) == original
    # The isolated intervention leaves every other solver and nonlinear
    # stopping/relaxation control byte-identical.
    begin = expected.index("    omega\n    {\n")
    end = expected.index('    "(U|k|omega', begin)
    assert expected[:begin] + expected[end:] == original


@pytest.mark.parametrize("value", [-1, 1.5, True, "1"])
def test_invalid_omega_minimum_is_not_silently_coerced(value):
    cfg = deepcopy(measured_configuration())
    cfg["solver"]["omega_min_iterations"] = value
    with pytest.raises(ValueError, match="omega_min_iterations"):
        _fv_solution(cfg, True)
