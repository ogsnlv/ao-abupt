"""Hard geometry checks for eight-weight sharp-trailing-edge CST designs."""
from __future__ import annotations

from dataclasses import dataclass
from math import comb

import numpy as np
from numpy.polynomial import Polynomial

from ao_abupt.cst import CSTParameters, coordinates_from_cst, surfaces_from_cst


class InfeasibleDesign(ValueError):
    """The requested design cannot satisfy all geometry and aerodynamic constraints."""


@dataclass(frozen=True)
class GeometryLimits:
    min_thickness_over_c: float = .06
    max_thickness_over_c: float = .20
    max_abs_camber_over_c: float = .08
    spar_x_over_c: float = .30
    min_spar_thickness_over_c: float = .06
    min_le_radius_over_c: float = .001
    max_body_curvature_times_c: float = 45.

    def __post_init__(self):
        if (not all(np.isfinite(v) and v > 0 for v in vars(self).values())
                or self.min_thickness_over_c >= self.max_thickness_over_c
                or self.spar_x_over_c >= 1 or self.min_spar_thickness_over_c > self.max_thickness_over_c):
            raise ValueError("Invalid CST geometry limits")


def _gap_minimum(weights: np.ndarray) -> float:
    # For a sharp TE, the shared leading-edge modification cancels. On (0,1)
    # the gap has the sign of a degree-seven polynomial. Check its extrema
    # as well as both limits so a crossing between contour points cannot hide.
    x = Polynomial([0., 1.])
    gap = sum(float(w) * comb(7, i) * x**i * (1 - x)**(7 - i) for i, w in enumerate(weights))
    roots = gap.deriv().roots()
    stationary = roots.real[(abs(roots.imag) < 1e-9) & (roots.real > 0) & (roots.real < 1)]
    return float(np.min(gap(np.r_[0., stationary, 1.])))


DEFAULT_LIMITS = GeometryLimits()


def check_geometry(vector, limits: GeometryLimits = DEFAULT_LIMITS, bounds: dict | None = None) -> dict:
    p = np.asarray(vector, dtype=float)
    if p.shape != (18,) or not np.isfinite(p).all() or p[-1] != 0:
        raise InfeasibleDesign("A finite 18-parameter CST vector with a sharp trailing edge is required")
    if bounds is not None:
        lo, hi = np.asarray(bounds["min"]), np.asarray(bounds["max"])
        if (lo.shape != p.shape or hi.shape != p.shape or not np.isfinite([lo, hi]).all()
                or np.any(lo > hi) or np.any(p < lo) or np.any(p > hi)):
            raise InfeasibleDesign("CST design exceeds finite training bounds")
    gap = _gap_minimum(p[:8] - p[8:16])
    if gap <= 0:
        raise InfeasibleDesign("Upper and lower surfaces cross or touch inside the chord, or have a degenerate edge")
    radius = .5 * min(p[0] ** 2, p[8] ** 2)
    if p[0] <= 0 or p[8] >= 0 or radius < limits.min_le_radius_over_c:
        raise InfeasibleDesign("Invalid leading-edge shape or radius")
    cst = CSTParameters(p[:8], p[8:16], p[-2], p[-1])
    contour = coordinates_from_cst(cst, 1025)
    upper, lower = contour[:1025, 1][::-1], contour[1024:, 1]
    thickness = float((upper - lower).max())
    camber = float(np.max(np.abs((upper + lower) / 2)))
    spar_lo, spar_hi = surfaces_from_cst(cst, np.array([limits.spar_x_over_c]))
    spar = float(spar_hi[0] - spar_lo[0])
    # Circumcircle curvature away from the nose and the closed trailing edge.
    a, b = np.diff(contour, axis=0)[:-1], np.diff(contour, axis=0)[1:]
    area = np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])
    curvature = 2 * area / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
                            * np.linalg.norm(a + b, axis=1))
    x = contour[1:-1, 0]
    max_curvature = float(curvature[(x >= .01) & (x <= .99)].max())
    if not limits.min_thickness_over_c <= thickness <= limits.max_thickness_over_c:
        raise InfeasibleDesign("Maximum thickness is outside the design limits")
    if camber > limits.max_abs_camber_over_c:
        raise InfeasibleDesign("Camber exceeds the design limit")
    if spar < limits.min_spar_thickness_over_c:
        raise InfeasibleDesign("Insufficient thickness at the spar")
    if not np.isfinite(max_curvature) or max_curvature > limits.max_body_curvature_times_c:
        raise InfeasibleDesign("Body curvature exceeds the smoothness limit")
    return {"max_thickness_over_c": thickness, "max_abs_camber_over_c": camber,
            "spar_thickness_over_c": spar, "min_le_radius_over_c": float(radius),
            "min_gap_polynomial": gap, "max_body_curvature_times_c": max_curvature}


class ShapeSupport:
    """Nearest training shape distance using training-only standardized CST weights."""

    def __init__(self, vectors, groups, moments: dict):
        self.mean = np.asarray(moments["mean"])
        self.std = np.asarray(moments["std"])
        self.training = (np.asarray(vectors) - self.mean) / self.std
        groups = np.asarray(groups)
        if self.training.shape != (len(groups), 18) or not len(groups) or not np.isfinite(self.training).all():
            raise ValueError("Expected finite training CST vectors and geometry groups")
        distances = np.linalg.norm(self.training[:, None] - self.training[None, :], axis=-1)
        distances[groups[:, None] == groups[None, :]] = np.inf
        self.threshold = (float(np.quantile(distances.min(axis=1), .95))
                          if len(np.unique(groups)) > 1 else None)

    def assess(self, vector) -> dict:
        scaled = (np.asarray(vector) - self.mean) / self.std
        nearest = float(np.linalg.norm(self.training - scaled, axis=-1).min())
        return {"nearest_training_distance": nearest,
                "training_leave_group_out_p95": self.threshold,
                "unfamiliar_shape": None if self.threshold is None else nearest > self.threshold}
