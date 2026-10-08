import numpy as np

from aerofoam_upt.cst import coordinates_from_cst, fit_cst
from aerofoam_upt.naca import naca4_coordinates


def test_cst_roundtrip_naca2412():
    contour = naca4_coordinates("2412", n_points_per_side=241, closed_te=True)
    params, rmse = fit_cst(contour, n_weights_per_side=8)
    reconstructed = coordinates_from_cst(params, n_points_per_side=241)
    assert reconstructed.shape == contour.shape
    assert rmse < 2.0e-3
    assert np.max(np.abs(reconstructed[:, 1] - contour[:, 1])) < 1.0e-2
