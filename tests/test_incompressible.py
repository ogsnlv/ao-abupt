import json
from pathlib import Path

import numpy as np
import pytest

from aerofoam_upt.case import render_case
from aerofoam_upt.config import load_config
from aerofoam_upt.extract import _pressure_and_shear_scales
from aerofoam_upt.physics import solver_family_metadata, state_from_re_ma


def test_incompressible_case_uses_native_units_and_low_re_wall(tmp_path):
    cfg = load_config(Path(__file__).resolve().parents[1] / 'config/workflow.example.yaml')
    cfg['solver']['family'] = 'incompressible_steady_rans'
    cfg['solver']['simple_consistent'] = True
    cfg['solver'].update(turbulence_convection='upwind',
                         nonorthogonal_correction='corrected',
                         gradient_scheme='Gauss linear')
    cfg['solver']['residual_control'].pop('e')
    thermo = cfg['sampling']['thermodynamic_state']
    row = state_from_re_ma(500000, .07, 4, .001, .01, **{
        key: thermo[key] for key in ('chord_m', 'temperature_K', 'gamma',
             'gas_constant_J_kgK', 'sutherland_As', 'sutherland_Ts_K')}).as_dict()
    for key in ('drag_dir', 'lift_dir', 'velocity_vector'):
        for i, value in enumerate(row.pop(key)):
            row[f'{key}_{i}'] = value
    row.update(case_id='test', airfoil_id='naca0012')
    case = tmp_path / 'case'
    render_case(row, case, tmp_path / 'mesh', cfg)
    p = (case / '0/p').read_text()
    assert '[0 2 -2 0 0 0 0]' in p
    assert 'internalField   uniform 0;' in p
    assert 'type            fixedValue;' in (case / '0/k').read_text()
    assert 'value           uniform 0;' in (case / '0/k').read_text()
    assert not (case / '0/T').exists()
    assert not (case / 'constant/thermophysicalProperties').exists()
    assert 'nu [0 2 -1 0 0 0 0]' in (case / 'constant/transportProperties').read_text()
    assert 'application     simpleFoam;' in (case / 'system/controlDict').read_text()
    assert 'runParallel simpleFoam' in (case / 'Allrun').read_text()
    solution = (case / 'system/fvSolution').read_text()
    assert 'consistent      yes;' in solution
    assert '|e|' not in solution
    assert 'div(phi,e)' not in (case / 'system/fvSchemes').read_text()
    expected_schemes = (Path(__file__).parent / 'fixtures/fvSchemes.naca_classic_unlimited').read_text()
    assert (case / 'system/fvSchemes').read_text() == expected_schemes
    assert 'limitTemperature' not in (case / 'system/fvOptions').read_text()
    assert 'rho             rhoInf;' in (case / 'system/functions').read_text()
    metadata = json.loads((case / 'case.json').read_text())
    assert metadata['wall_k_boundary_condition'] == 'fixedValue_zero'
    for key, value in solver_family_metadata('incompressible_steady_rans').items():
        assert metadata[key] == value


def test_kinematic_and_dynamic_fields_give_identical_coefficients():
    rho, u, p_inf = 1.225, 24., 101325.
    dynamic_delta_p = np.array([-200., 50.])
    dynamic_shear = np.array([1., -2.])
    common = dict(velocity_m_s=u, pressure_Pa=p_inf, dynamic_pressure_Pa=.5*rho*u*u)
    compressed = dict(common, **solver_family_metadata('compressible_steady_rans'))
    incompressible = dict(common, **solver_family_metadata('incompressible_steady_rans'))
    p_ref, scale = _pressure_and_shear_scales(compressed)
    cp = (p_inf + dynamic_delta_p - p_ref) / scale
    ctau = dynamic_shear / scale
    inc_ref, inc_scale = _pressure_and_shear_scales(incompressible)
    assert np.allclose(cp, (dynamic_delta_p/rho-inc_ref)/inc_scale)
    assert np.allclose(ctau, (dynamic_shear/rho)/inc_scale)
    incompressible['wall_shear_convention'] = 'dynamic_Pa'
    with pytest.raises(ValueError, match='conventions disagree'):
        _pressure_and_shear_scales(incompressible)


def test_explicit_turbulence_convection_is_validated_and_rendered():
    from aerofoam_upt.case import _fv_schemes
    default_inc = _fv_schemes(True, True)
    assert 'turbulence      bounded Gauss linearUpwind limited;' in default_inc
    upwind = _fv_schemes(True, True, 'upwind')
    assert 'turbulence      bounded Gauss upwind;' in upwind
    # Momentum accuracy and all other discretization choices stay unchanged.
    assert upwind == default_inc.replace(
        'turbulence      bounded Gauss linearUpwind limited;',
        'turbulence      bounded Gauss upwind;')
    assert 'turbulence      bounded Gauss upwind;' in _fv_schemes(True, False)
    with pytest.raises(ValueError, match='turbulence_convection'):
        _fv_schemes(True, True, 'typo')


def test_transition_relaxation_overrides_preserve_other_equations():
    from aerofoam_upt.case import _fv_solution
    cfg = load_config(Path(__file__).resolve().parents[1] / 'config/workflow.example.yaml')
    cfg['solver']['family'] = 'incompressible_steady_rans'
    baseline = _fv_solution(cfg, True)
    assert '"(k|omega|ReThetat|gammaInt)" 0.9;' in baseline
    cfg['solver']['relaxation_factors'] = {'ReThetat': .2, 'gammaInt': .2}
    damped = _fv_solution(cfg, True)
    assert '"(k|omega)" 0.9;' in damped
    assert 'ReThetat        0.2;' in damped
    assert 'gammaInt        0.2;' in damped
    assert 'U               0.9;' in damped
    assert 'p               1;' in damped
    cfg['solver']['relaxation_factors']['gammaInt'] = 0
    with pytest.raises(ValueError, match='Relaxation factors'):
        _fv_solution(cfg, True)


def test_nonorthogonal_correction_is_explicit_and_validated():
    from aerofoam_upt.case import _fv_schemes
    baseline = _fv_schemes(True, True, 'upwind')
    corrected = _fv_schemes(True, True, 'upwind', 'corrected')
    assert 'default         Gauss linear corrected;' in corrected
    assert 'default         corrected;' in corrected
    assert corrected == baseline.replace('limited 0.5', 'corrected')
    with pytest.raises(ValueError, match='nonorthogonal_correction'):
        _fv_schemes(True, True, 'upwind', 'uncorrected')


def test_gradient_scheme_reproduces_converged_naca_dictionary():
    from aerofoam_upt.case import _fv_schemes
    # Golden dictionary from the controlled NACA0012 Re500k/alpha4 study:
    # classical SIMPLE, native Gauss gradients, upwind turbulence, corrected
    # nonorthogonal terms. That case met unchanged residual/force/y+ gates.
    expected = (Path(__file__).parent / 'fixtures/fvSchemes.naca_classic_unlimited').read_text()
    rendered = _fv_schemes(True, True, 'upwind', 'corrected', 'Gauss linear')
    assert rendered == expected
    default = _fv_schemes(True, True, 'upwind', 'corrected')
    assert default.replace('limited         cellLimited Gauss linear 1;',
                           'limited         Gauss linear;') == expected
    with pytest.raises(ValueError, match='gradient_scheme'):
        _fv_schemes(True, True, 'upwind', 'corrected', 'typo')
