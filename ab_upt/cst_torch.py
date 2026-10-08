"""Differentiable CST/Kulfan geometry for surrogate-based optimization."""
from __future__ import annotations

from math import comb

import torch
from torch import nn


class DifferentiableCSTAirfoil(nn.Module):
    """Map the canonical 18-parameter vector to a closed 2D contour.

    Vector order is upper weights, lower weights, leading-edge-modification
    weight, and trailing-edge thickness. The output order is upper TE -> LE ->
    lower TE, matching the geometry branch in the generated dataset.
    """

    def __init__(
        self,
        n_weights_per_side: int = 8,
        n_points_per_side: int = 241,
        n1: float = 0.5,
        n2: float = 1.0,
    ) -> None:
        super().__init__()
        self.n_weights = n_weights_per_side
        self.n_points_per_side = n_points_per_side
        theta = torch.linspace(torch.pi, 0.0, n_points_per_side, dtype=torch.float64)
        x = 0.5 * (1.0 + torch.cos(theta))
        order = n_weights_per_side - 1
        bernstein = torch.stack(
            [
                comb(order, i) * x**i * (1.0 - x) ** (order - i)
                for i in range(order + 1)
            ],
            dim=-1,
        )
        class_function = x**n1 * (1.0 - x) ** n2
        lem_basis = x * (1.0 - x) ** (n_weights_per_side + 0.5)
        self.register_buffer("x", x.float(), persistent=False)
        self.register_buffer("bernstein", bernstein.float(), persistent=False)
        self.register_buffer("class_function", class_function.float(), persistent=False)
        self.register_buffer("lem_basis", lem_basis.float(), persistent=False)

    @property
    def parameter_count(self) -> int:
        return 2 * self.n_weights + 2

    def forward(self, cst_vector: torch.Tensor) -> torch.Tensor:
        squeeze = cst_vector.ndim == 1
        if squeeze:
            cst_vector = cst_vector.unsqueeze(0)
        if cst_vector.ndim != 2 or cst_vector.shape[-1] != self.parameter_count:
            raise ValueError(
                f"Expected [batch, {self.parameter_count}] CST vectors, got {tuple(cst_vector.shape)}"
            )

        upper = cst_vector[:, : self.n_weights]
        lower = cst_vector[:, self.n_weights : 2 * self.n_weights]
        leading = cst_vector[:, -2:-1]
        te = cst_vector[:, -1:]

        shape_upper = torch.einsum("pn,bn->bp", self.bernstein, upper)
        shape_lower = torch.einsum("pn,bn->bp", self.bernstein, lower)
        y_upper = self.class_function * shape_upper + 0.5 * self.x * te + self.lem_basis * leading
        y_lower = self.class_function * shape_lower - 0.5 * self.x * te + self.lem_basis * leading

        contour_x = torch.cat([self.x.flip(0), self.x[1:]], dim=0)
        contour_y = torch.cat([y_upper.flip(1), y_lower[:, 1:]], dim=1)
        contour = torch.stack([contour_x.expand_as(contour_y), contour_y], dim=-1)
        return contour[0] if squeeze else contour

    def surface_segments(
        self, cst_vector: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return segment midpoints, body-outward normals, and ds/c.

        All operations are differentiable with respect to the CST coefficients.
        """
        contour = self(cst_vector)
        squeeze = contour.ndim == 2
        if squeeze:
            contour = contour.unsqueeze(0)
        delta = contour[:, 1:, :] - contour[:, :-1, :]
        ds = torch.linalg.vector_norm(delta, dim=-1).clamp_min(1e-12)
        midpoint = 0.5 * (contour[:, 1:, :] + contour[:, :-1, :])
        # The canonical contour is counter-clockwise. The body-outward normal is
        # the right-hand normal to the tangent: (dz, -dx).
        normal = torch.stack([delta[..., 1], -delta[..., 0]], dim=-1) / ds[..., None]
        if squeeze:
            return midpoint[0], normal[0], ds[0]
        return midpoint, normal, ds
