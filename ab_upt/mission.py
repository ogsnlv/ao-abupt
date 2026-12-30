"""Section profile energy at prescribed lift, using the CFD reference atmosphere."""
from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import asdict, dataclass

import numpy as np

from ao_abupt.physics import sutherland_dynamic_viscosity

from .design_space import GeometryLimits, InfeasibleDesign


@dataclass(frozen=True)
class OperatingPoint:
    phase: str
    reynolds: float
    mach: float
    turbulence_intensity: float
    target_cl: float
    energy_weight: float

    def conditions(self, alpha_deg) -> np.ndarray:
        angle = np.deg2rad(np.atleast_1d(alpha_deg))
        return np.column_stack((np.full_like(angle, math.log10(self.reynolds)),
                                np.full_like(angle, self.mach), np.sin(angle), np.cos(angle),
                                np.full_like(angle, math.log10(self.turbulence_intensity))))


@dataclass(frozen=True)
class Mission:
    points: tuple[OperatingPoint, ...]
    alpha_deg: tuple[float, float]
    max_abs_cm: float
    lift_tolerance: float
    min_lift_slope_per_degree: float
    scan_points: int
    max_root_iterations: int
    geometry: GeometryLimits
    objective: str
    nominal_tu: float

    @classmethod
    def from_config(cls, config: dict, sampling: dict, geometry: dict | None = None) -> Mission:
        """Map dimensional flight states to the Re-equivalent reference-chord solver inputs."""
        def positive(value, name):
            number = float(value)
            if not math.isfinite(number) or number <= 0 or isinstance(value, bool):
                raise ValueError(f"{name} must be finite and positive")
            return number

        def inside(name, value):
            a, b = sampling[name]
            if not a <= value <= b:
                raise ValueError(f"Mission {name}={value:g} lies outside [{a}, {b}]")

        alpha = tuple(map(float, config["alpha_deg"]))
        if len(alpha) != 2 or not alpha[0] < alpha[1]:
            raise ValueError("Mission alpha_deg must be an increasing pair")
        for angle in alpha:
            inside("alpha_deg", angle)
        objective = config["objective"]
        if objective not in ("robust", "nominal"):
            raise ValueError("Choose a robust or nominal objective")
        for key, minimum in (("scan_points", 2), ("max_root_iterations", 1)):
            if type(config[key]) is not int or config[key] < minimum:
                raise ValueError(f"{key} must be an integer of at least {minimum}")
        nominal = positive(config["nominal_turbulence_intensity"], "nominal_turbulence_intensity")
        scenarios = [positive(value, "turbulence_intensity") for value in config["turbulence_intensities"]]
        if nominal not in scenarios or len(set(scenarios)) != len(scenarios):
            raise ValueError("Turbulence scenarios must be distinct and include nominal Tu")
        for tu in scenarios:
            inside("turbulence_intensity", tu)
        thermo = sampling["thermodynamic_state"]
        temperature = positive(thermo["temperature_K"], "temperature_K")
        rt = positive(thermo["gas_constant_J_kgK"], "gas_constant_J_kgK") * temperature
        rho = positive(thermo["pressure_Pa"], "pressure_Pa") / rt
        sound = math.sqrt(positive(thermo["gamma"], "gamma") * rt)
        mu = sutherland_dynamic_viscosity(temperature, float(thermo["sutherland_As"]),
                                          float(thermo["sutherland_Ts_K"]))
        c = positive(config["physical_chord_m"], "physical_chord_m")
        reference_chord = positive(thermo["chord_m"], "chord_m")
        loading = positive(config["lift_newton_per_m"], "lift_newton_per_m")
        names, points = set(), []
        for phase in config["phases"]:
            name = phase["name"]
            if not isinstance(name, str) or not name.strip() or name in names:
                raise ValueError("Mission phase names must be unique and nonempty")
            names.add(name)
            speed = positive(phase["speed_m_s"], "speed_m_s")
            seconds = 60 * positive(phase["duration_min"], "duration_min")
            q = .5 * rho * speed**2
            reynolds = rho * speed * c / mu
            mach = speed * c / (reference_chord * sound)
            inside("reynolds", reynolds)
            inside("mach", mach)
            for tu in scenarios:
                points.append(OperatingPoint(name, reynolds, mach, tu, loading / (q * c),
                                             seconds * q * speed * c))
        if not points:
            raise ValueError("At least one mission phase is required")
        limits = GeometryLimits(**config["geometry"])
        if geometry:
            if (geometry["cst_weights_per_side"] != 8 or geometry["cst_n1"] != .5 or geometry["cst_n2"] != 1
                    or geometry["force_sharp_te"] is not True):
                raise ValueError("Mission requires the sharp-TE eight-weight CST basis")
            if (limits.min_thickness_over_c < geometry["min_thickness_over_c"]
                    or limits.max_thickness_over_c > geometry["max_thickness_over_c"]
                    or limits.max_abs_camber_over_c > geometry["max_abs_camber_over_c"]):
                raise ValueError("Mission geometry limits exceed the training envelope")
        return cls(tuple(points), alpha, positive(config["max_abs_cm"], "max_abs_cm"),
                   positive(config["lift_tolerance"], "lift_tolerance"),
                   positive(config["min_lift_slope_per_degree"], "min_lift_slope_per_degree"),
                   config["scan_points"], config["max_root_iterations"], limits, objective, nominal)


def _ensemble(values, count: int) -> np.ndarray:
    prediction = np.asarray(values, dtype=float)
    if prediction.ndim == 2:
        prediction = prediction[None]
    if prediction.ndim != 3 or prediction.shape[1:] != (count, 3) or prediction.shape[0] == 0:
        raise ValueError("Expected [members, conditions, 3] predictions of Cl, Cd and Cm")
    if not np.isfinite(prediction).all():
        raise InfeasibleDesign("Nonfinite aerodynamic prediction")
    return prediction


def solve_lift(point: OperatingPoint, mission: Mission, predict: Callable[[np.ndarray], np.ndarray]) -> dict:
    """Find the first increasing lift crossing and refine it with bracketed interpolation."""
    def evaluate(angles):
        conditions = point.conditions(angles)
        return _ensemble(predict(conditions), len(conditions))

    low, high = mission.alpha_deg
    grid = np.linspace(low, high, mission.scan_points)
    residuals = evaluate(grid).mean(axis=0)[:, 0] - point.target_cl
    tol = mission.lift_tolerance
    ascending = (residuals[:-1] <= tol) & (residuals[1:] >= -tol) & (np.diff(residuals) > 0)
    candidates = np.flatnonzero(ascending)
    if not len(candidates):
        raise InfeasibleDesign(f"Unreachable lift in {point.phase} at Tu={point.turbulence_intensity:g}")
    i = int(candidates[0])
    a, b = grid[i:i + 2]
    fa, fb = residuals[i:i + 2]
    for iteration in range(mission.max_root_iterations):
        if abs(fa) <= tol or abs(fb) <= tol:
            alpha = a if abs(fa) < abs(fb) else b
        else:
            # Periodic bisection prevents one endpoint stalling on curved lift polars.
            alpha = a - fa * (b - a) / (fb - fa) if iteration % 3 != 2 else (a + b) / 2
        members = evaluate([alpha])[:, 0]
        cl, cd, cm = members.mean(axis=0)
        residual = cl - point.target_cl
        if abs(residual) <= tol:
            break
        if residual > 0:
            b, fb = alpha, residual
        else:
            a, fa = alpha, residual
    else:
        raise InfeasibleDesign(f"Lift solve did not converge in {point.phase}")
    if np.any(members[:, 1] <= 0):
        raise InfeasibleDesign(f"Nonpositive drag at target lift in {point.phase}")
    if np.max(np.abs(members[:, 2])) > mission.max_abs_cm:
        raise InfeasibleDesign(f"Pitching moment exceeds the limit in {point.phase}")
    left, right = max(low, alpha - .02), min(high, alpha + .02)
    probe = evaluate([left, right]).mean(axis=0)
    dcl, dcd, _ = (probe[1] - probe[0]) / (right - left)
    if dcl < mission.min_lift_slope_per_degree:
        raise InfeasibleDesign(f"Insufficient positive lift slope in {point.phase}")
    spread = dict(zip(("cl", "cd", "cm"), members.std(axis=0, ddof=1).tolist())) if len(members) > 1 else None
    return {**asdict(point), "alpha_deg": float(alpha), "cl": float(cl), "cd": float(cd),
            "cm": float(cm), "lift_error": float(residual), "dcl_per_degree": float(dcl),
            "dcd_dcl": float(dcd / dcl), "members": len(members), "coefficient_std": spread}


def evaluate_mission(mission: Mission, predict: Callable[[np.ndarray], np.ndarray]) -> dict:
    """Each Tu has its own incidence. Select the worst drag separately for each phase."""
    results = [solve_lift(point, mission, predict) for point in mission.points]
    phases = dict.fromkeys(point.phase for point in mission.points)
    robust = nominal = 0.
    for phase in phases:
        rows = [row for row in results if row["phase"] == phase]
        worst = max(rows, key=lambda row: row["cd"])
        typical = next(row for row in rows if row["turbulence_intensity"] == mission.nominal_tu)
        robust += worst["energy_weight"] * worst["cd"]
        nominal += typical["energy_weight"] * typical["cd"]
        for row in rows:
            row["active"] = row is (worst if mission.objective == "robust" else typical)
    return {"objective": mission.objective, "energy_j_per_m": robust if mission.objective == "robust" else nominal,
            "robust_energy_j_per_m": robust, "nominal_energy_j_per_m": nominal, "states": results}
