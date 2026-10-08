import torch

from ab_upt.cst_torch import DifferentiableCSTAirfoil


def test_differentiable_cst_has_gradients():
    layer = DifferentiableCSTAirfoil()
    vector = torch.zeros(18, requires_grad=True)
    vector.data[:8] = 0.15
    vector.data[8:16] = -0.15
    contour = layer(vector)
    midpoint, normal, ds = layer.surface_segments(vector)
    loss = contour[:, 1].square().mean() + midpoint[:, 1].mean() + normal.square().mean() + ds.mean()
    loss.backward()
    assert vector.grad is not None
    assert torch.all(torch.isfinite(vector.grad))
    assert contour.shape == (481, 2)
    assert midpoint.shape == (480, 2)
