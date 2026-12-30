from __future__ import annotations

import numpy as np

from .cst import cosine_spacing


def naca4_coordinates(code: str, n_points_per_side: int = 241, closed_te: bool = True) -> np.ndarray:
    """Generate a four-digit NACA contour in Selig order."""
    code = code.lower().replace("naca", "").strip()
    if len(code) != 4 or not code.isdigit():
        raise ValueError(f"Expected a four-digit NACA code, got {code!r}")

    m = int(code[0]) / 100.0
    p = int(code[1]) / 10.0
    t = int(code[2:]) / 100.0
    x = cosine_spacing(n_points_per_side)

    te_coefficient = -0.1036 if closed_te else -0.1015
    yt = 5.0 * t * (
        0.2969 * np.sqrt(x)
        - 0.1260 * x
        - 0.3516 * x**2
        + 0.2843 * x**3
        + te_coefficient * x**4
    )

    if m == 0.0 or p == 0.0:
        yc = np.zeros_like(x)
        dyc_dx = np.zeros_like(x)
    else:
        fore = x <= p
        yc = np.where(
            fore,
            m / p**2 * (2.0 * p * x - x**2),
            m / (1.0 - p) ** 2 * ((1.0 - 2.0 * p) + 2.0 * p * x - x**2),
        )
        dyc_dx = np.where(
            fore,
            2.0 * m / p**2 * (p - x),
            2.0 * m / (1.0 - p) ** 2 * (p - x),
        )

    theta = np.arctan(dyc_dx)
    xu = x - yt * np.sin(theta)
    yu = yc + yt * np.cos(theta)
    xl = x + yt * np.sin(theta)
    yl = yc - yt * np.cos(theta)

    return np.column_stack(
        [
            np.concatenate([xu[::-1], xl[1:]]),
            np.concatenate([yu[::-1], yl[1:]]),
        ]
    )
