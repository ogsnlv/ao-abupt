from __future__ import annotations

from dataclasses import asdict, dataclass
from math import cos, log10, pi, sin, sqrt


def solver_family_metadata(family: str) -> dict[str, str]:
    conventions = {
        "compressible_steady_rans": ("rhoSimpleFoam", "absolute_Pa", "dynamic_Pa"),
        "incompressible_steady_rans": ("simpleFoam", "kinematic_gauge", "kinematic_m2_s2"),
    }
    if family not in conventions:
        raise ValueError(f"Unsupported solver family: {family}")
    executable, pressure, shear = conventions[family]
    return {"solver_family": family, "solver_executable": executable,
            "pressure_convention": pressure, "wall_shear_convention": shear}


@dataclass(frozen=True)
class FlowState:
    reynolds: float
    mach: float
    alpha_deg: float
    turbulence_intensity: float
    chord_m: float
    temperature_K: float
    dynamic_viscosity_Pa_s: float
    speed_of_sound_m_s: float
    velocity_m_s: float
    density_kg_m3: float
    pressure_Pa: float
    turbulent_k_m2_s2: float
    turbulent_omega_s1: float
    re_thetat: float
    gamma_int: float
    drag_dir: tuple[float, float, float]
    lift_dir: tuple[float, float, float]
    velocity_vector: tuple[float, float, float]

    @property
    def dynamic_pressure_Pa(self) -> float:
        return 0.5 * self.density_kg_m3 * self.velocity_m_s**2

    def as_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["dynamic_pressure_Pa"] = self.dynamic_pressure_Pa
        data["log10_reynolds"] = log10(self.reynolds)
        data["sin_alpha"] = sin(self.alpha_deg * pi / 180.0)
        data["cos_alpha"] = cos(self.alpha_deg * pi / 180.0)
        data["log10_turbulence_intensity"] = log10(self.turbulence_intensity)
        return data


def sutherland_dynamic_viscosity(temperature_K: float, As: float, Ts_K: float) -> float:
    if temperature_K <= 0:
        raise ValueError("Temperature must be positive")
    return As * sqrt(temperature_K) / (1.0 + Ts_K / temperature_K)


def transition_re_thetat_from_tu(turbulence_intensity_fraction: float) -> float:
    """OpenFOAM Langtry-Menter freestream correlation for zero pressure gradient.

    The model correlation uses turbulence intensity in percent, while the public
    workflow configuration uses a fraction (e.g. 0.001 for 0.1%).
    """
    if turbulence_intensity_fraction <= 0:
        raise ValueError("Turbulence intensity must be positive")
    tu = 100.0 * turbulence_intensity_fraction
    if tu <= 1.3:
        value = 1173.51 - 589.428 * tu + 0.2196 / tu**2
    else:
        if tu <= 0.5658:
            # Guard against the high-Tu branch singularity, although this branch
            # should only be used above 1.3 percent.
            tu = 0.5658 + 1e-8
        value = 331.50 * (tu - 0.5658) ** (-0.671)
    return max(float(value), 20.0)


def state_from_re_ma(
    reynolds: float,
    mach: float,
    alpha_deg: float,
    turbulence_intensity: float,
    turbulent_length_scale_over_c: float,
    chord_m: float,
    temperature_K: float,
    gamma: float,
    gas_constant_J_kgK: float,
    sutherland_As: float,
    sutherland_Ts_K: float,
    c_mu: float = 0.09,
) -> FlowState:
    """Construct a thermodynamically consistent perfect-gas state.

    At fixed chord and temperature, independently specifying Re and Ma requires
    adjusting density/pressure. This function performs that mapping explicitly.
    """
    if reynolds <= 0 or not 0 < mach < 1:
        raise ValueError("Require Re > 0 and 0 < Mach < 1")
    if chord_m <= 0 or turbulent_length_scale_over_c <= 0:
        raise ValueError("Chord and turbulent length scale must be positive")

    mu = sutherland_dynamic_viscosity(temperature_K, sutherland_As, sutherland_Ts_K)
    speed_of_sound = sqrt(gamma * gas_constant_J_kgK * temperature_K)
    velocity = mach * speed_of_sound
    density = reynolds * mu / (velocity * chord_m)
    pressure = density * gas_constant_J_kgK * temperature_K

    k = 1.5 * (velocity * turbulence_intensity) ** 2
    length_scale = turbulent_length_scale_over_c * chord_m
    omega = sqrt(max(k, 1e-30)) / (c_mu**0.25 * length_scale)
    re_thetat = transition_re_thetat_from_tu(turbulence_intensity)

    alpha = alpha_deg * pi / 180.0
    # Geometry is LE -> TE along +x with the upper surface at +z. Positive
    # aerodynamic incidence therefore has an incoming flow with positive Uz.
    # This also makes a symmetric airfoil produce positive Cl at positive alpha.
    drag = (cos(alpha), 0.0, sin(alpha))
    lift = (-sin(alpha), 0.0, cos(alpha))
    velocity_vector = tuple(velocity * component for component in drag)

    return FlowState(
        reynolds=float(reynolds),
        mach=float(mach),
        alpha_deg=float(alpha_deg),
        turbulence_intensity=float(turbulence_intensity),
        chord_m=float(chord_m),
        temperature_K=float(temperature_K),
        dynamic_viscosity_Pa_s=float(mu),
        speed_of_sound_m_s=float(speed_of_sound),
        velocity_m_s=float(velocity),
        density_kg_m3=float(density),
        pressure_Pa=float(pressure),
        turbulent_k_m2_s2=float(k),
        turbulent_omega_s1=float(omega),
        re_thetat=float(re_thetat),
        gamma_int=1.0,
        drag_dir=drag,
        lift_dir=lift,
        velocity_vector=velocity_vector,
    )


def turbulent_flat_plate_cf(reynolds: float) -> float:
    """Conservative skin-friction estimate used only for first-cell sizing."""
    if reynolds <= 0:
        raise ValueError("Reynolds number must be positive")
    return 0.026 / reynolds ** (1.0 / 7.0)


def first_cell_height_for_y_plus(
    reynolds: float,
    chord_m: float,
    target_y_plus: float,
    safety_factor: float = 1.0,
) -> float:
    cf = turbulent_flat_plate_cf(reynolds)
    y_over_c = target_y_plus / (reynolds * sqrt(cf / 2.0))
    return float(chord_m * y_over_c * safety_factor)


def geometric_grading_for_first_cell(
    total_length: float,
    n_cells: int,
    first_cell_height: float,
) -> tuple[float, float]:
    """Return (cell expansion ratio, OpenFOAM overall grading).

    Solves ``L = h1 * (r^N - 1)/(r - 1)`` for ``r``. If a uniform grid is
    already fine enough, returns r=1 and grading=1.
    """
    if total_length <= 0 or n_cells < 1 or first_cell_height <= 0:
        raise ValueError("Invalid geometric-series inputs")
    if first_cell_height * n_cells >= total_length:
        return 1.0, 1.0

    lo, hi = 1.0 + 1e-12, 2.0

    def series_sum(r: float) -> float:
        return first_cell_height * (r**n_cells - 1.0) / (r - 1.0)

    while series_sum(hi) < total_length:
        hi *= 1.25
        if hi > 10.0:
            raise ValueError("Could not determine a reasonable radial expansion ratio")

    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if series_sum(mid) < total_length:
            lo = mid
        else:
            hi = mid
    r = 0.5 * (lo + hi)
    return float(r), float(r ** (n_cells - 1))
