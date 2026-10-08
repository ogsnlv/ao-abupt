import math

import pytest

from aerofoam_upt.physics import (
    first_cell_height_for_y_plus,
    state_from_re_ma,
    transition_re_thetat_from_tu,
)


def test_state_recovers_requested_re_and_mach():
    state = state_from_re_ma(
        reynolds=3.0e6,
        mach=0.4,
        alpha_deg=5.0,
        turbulence_intensity=0.001,
        turbulent_length_scale_over_c=0.01,
        chord_m=1.0,
        temperature_K=288.15,
        gamma=1.4,
        gas_constant_J_kgK=287.05,
        sutherland_As=1.458e-6,
        sutherland_Ts_K=110.4,
    )
    recovered_re = state.density_kg_m3 * state.velocity_m_s * state.chord_m / state.dynamic_viscosity_Pa_s
    recovered_ma = state.velocity_m_s / state.speed_of_sound_m_s
    assert math.isclose(recovered_re, 3.0e6, rel_tol=1e-12)
    assert math.isclose(recovered_ma, 0.4, rel_tol=1e-12)
    assert abs(sum(a * b for a, b in zip(state.drag_dir, state.lift_dir))) < 1e-12
    assert state.velocity_vector[2] > 0
    assert state.lift_dir[0] < 0
    assert math.isclose(math.atan2(state.velocity_vector[2], state.velocity_vector[0]),
                        math.radians(state.alpha_deg))


def test_transition_and_first_cell_are_positive():
    assert transition_re_thetat_from_tu(0.001) > 20
    with pytest.raises(ValueError, match="low-turbulence"):
        transition_re_thetat_from_tu(0.02)
    assert first_cell_height_for_y_plus(2.0e7, 1.0, 1.0) > 0
