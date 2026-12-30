from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from math import comb

import numpy as np


@dataclass(frozen=True)
class CSTParameters:
    """AeroSandbox/NeuralFoil-compatible CST-with-LEM parameters."""

    upper_weights: np.ndarray
    lower_weights: np.ndarray
    leading_edge_weight: float = 0.0
    te_thickness: float = 0.0
    n1: float = 0.5
    n2: float = 1.0

    def vector(self) -> np.ndarray:
        """Return the canonical workflow vector: upper, lower, LEM, TE thickness."""
        return np.concatenate(
            [
                np.asarray(self.upper_weights, dtype=float),
                np.asarray(self.lower_weights, dtype=float),
                np.array([self.leading_edge_weight, self.te_thickness], dtype=float),
            ]
        )

    def as_dict(self) -> dict[str, object]:
        return {
            "upper_weights": np.asarray(self.upper_weights, dtype=float).tolist(),
            "lower_weights": np.asarray(self.lower_weights, dtype=float).tolist(),
            "leading_edge_weight": float(self.leading_edge_weight),
            "te_thickness": float(self.te_thickness),
            "n1": float(self.n1),
            "n2": float(self.n2),
        }

    @classmethod
    def from_mapping(cls, data: Mapping[str, object]) -> CSTParameters:
        return cls(
            upper_weights=np.asarray(data["upper_weights"], dtype=float),
            lower_weights=np.asarray(data["lower_weights"], dtype=float),
            leading_edge_weight=float(data.get("leading_edge_weight", 0.0)),
            te_thickness=float(data.get("te_thickness", data.get("TE_thickness", 0.0))),
            n1=float(data.get("n1", 0.5)),
            n2=float(data.get("n2", 1.0)),
        )


def cosine_spacing(n_points: int) -> np.ndarray:
    if n_points < 2:
        raise ValueError("n_points must be >= 2")
    theta = np.linspace(np.pi, 0.0, n_points)
    return 0.5 * (1.0 + np.cos(theta))


def _bernstein_matrix(x: np.ndarray, order: int) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return np.stack(
        [comb(order, i) * x**i * (1.0 - x) ** (order - i) for i in range(order + 1)],
        axis=1,
    )


def surfaces_from_cst(
    params: CSTParameters,
    x: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return lower and upper ordinates at normalized chordwise positions ``x``."""
    x = np.asarray(x, dtype=float)
    if np.any((x < -1e-12) | (x > 1.0 + 1e-12)):
        raise ValueError("CST x-coordinates must lie in [0, 1]")

    upper = np.asarray(params.upper_weights, dtype=float)
    lower = np.asarray(params.lower_weights, dtype=float)
    if upper.ndim != 1 or lower.ndim != 1 or len(upper) != len(lower):
        raise ValueError("upper_weights and lower_weights must be equal-length vectors")

    order = len(upper) - 1
    b = _bernstein_matrix(x, order)
    class_function = np.maximum(x, 0.0) ** params.n1 * np.maximum(1.0 - x, 0.0) ** params.n2

    y_upper = class_function * (b @ upper)
    y_lower = class_function * (b @ lower)

    # Same convention as AeroSandbox/NeuralFoil: finite TE thickness is split
    # symmetrically, and the LEM term shifts both surfaces.
    y_upper += 0.5 * x * params.te_thickness
    y_lower -= 0.5 * x * params.te_thickness
    lem = params.leading_edge_weight * x * (1.0 - x) ** (len(upper) + 0.5)
    y_upper += lem
    y_lower += lem
    return y_lower, y_upper


def coordinates_from_cst(
    params: CSTParameters,
    n_points_per_side: int = 241,
) -> np.ndarray:
    """Return a Selig-ordered contour: upper TE -> LE -> lower TE."""
    x = cosine_spacing(n_points_per_side)
    y_lower, y_upper = surfaces_from_cst(params, x)
    contour_x = np.concatenate([x[::-1], x[1:]])
    contour_y = np.concatenate([y_upper[::-1], y_lower[1:]])
    return np.column_stack([contour_x, contour_y])


def fit_cst(
    contour: np.ndarray,
    n_weights_per_side: int = 8,
    n1: float = 0.5,
    n2: float = 1.0,
    use_leading_edge_modification: bool = True,
    constrain_nonnegative_te: bool = True,
) -> tuple[CSTParameters, float]:
    """Least-squares CST-with-LEM fit to a normalized Selig-ordered contour.

    The matrix follows the parameterization used by AeroSandbox and NeuralFoil.
    The returned RMSE is computed in normalized ``y/c`` units.
    """
    contour = np.asarray(contour, dtype=float)
    if contour.ndim != 2 or contour.shape[1] != 2:
        raise ValueError("contour must have shape [N, 2]")

    x = np.clip(contour[:, 0], 0.0, 1.0)
    y = contour[:, 1]
    le_index = int(np.argmin(x))
    is_upper = np.arange(len(x)) <= le_index

    order = n_weights_per_side - 1
    b = _bernstein_matrix(x, order)
    class_function = x**n1 * np.maximum(1.0 - x, 0.0) ** n2
    weighted_b = class_function[:, None] * b

    lem_column = x * np.maximum(1.0 - x, 0.0) ** (n_weights_per_side + 0.5)
    if not use_leading_edge_modification:
        lem_column = np.zeros_like(lem_column)
    te_column = np.where(is_upper, 0.5 * x, -0.5 * x)

    zeros = np.zeros_like(weighted_b)
    lower_block = np.where(is_upper[:, None], zeros, weighted_b)
    upper_block = np.where(is_upper[:, None], weighted_b, zeros)
    matrix = np.column_stack([lower_block, upper_block, lem_column, te_column])

    solution, *_ = np.linalg.lstsq(matrix, y, rcond=None)
    lower = solution[:n_weights_per_side]
    upper = solution[n_weights_per_side : 2 * n_weights_per_side]
    leading = float(solution[-2]) if use_leading_edge_modification else 0.0
    te = float(solution[-1])

    if constrain_nonnegative_te and te < 0.0:
        solution_no_te, *_ = np.linalg.lstsq(matrix[:, :-1], y, rcond=None)
        lower = solution_no_te[:n_weights_per_side]
        upper = solution_no_te[n_weights_per_side : 2 * n_weights_per_side]
        leading = float(solution_no_te[-1]) if use_leading_edge_modification else 0.0
        te = 0.0

    params = CSTParameters(
        upper_weights=upper,
        lower_weights=lower,
        leading_edge_weight=leading,
        te_thickness=te,
        n1=n1,
        n2=n2,
    )
    reconstructed = coordinates_from_cst(params, n_points_per_side=(len(contour) + 1) // 2)
    if reconstructed.shape != contour.shape:
        # Evaluate directly at the original x-locations if the contour has an
        # unconventional number of duplicate points.
        y_lower, y_upper = surfaces_from_cst(params, x)
        reconstructed_y = np.where(is_upper, y_upper, y_lower)
    else:
        reconstructed_y = reconstructed[:, 1]
    rmse = float(np.sqrt(np.mean((reconstructed_y - y) ** 2)))
    return params, rmse
