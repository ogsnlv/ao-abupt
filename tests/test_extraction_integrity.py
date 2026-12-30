import json
from pathlib import Path

import numpy as np
import pytest

from ao_abupt.cst import CSTParameters, coordinates_from_cst, surfaces_from_cst
from ao_abupt.dataset import surface_layout
from ao_abupt.extract import (
    _body_normals_from_cst,
    _integrate_surface,
    _require_finite,
    _surface_geometry,
    extract_case,
)
from ao_abupt.physics import solver_family_metadata
from ao_abupt.vtk_legacy import VTKMesh, find_legacy_vtk_pair


def _write_metadata(path: Path, time: int):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"# vtk DataFile Version 2.0\nfield\nASCII\nDATASET POLYDATA\nFIELD FieldData 1\nTimeValue 1 1 float\n{time}\n")


def test_vtk_boundary_selection_ignores_project_name(tmp_path: Path):
    case = tmp_path / "airfoil_project" / "airfoil_case"
    internal = case / "VTK" / "case_500.vtk"
    surface = case / "VTK" / "aerofoil" / "aerofoil_500.vtk"
    _write_metadata(internal, 500)
    _write_metadata(surface, 500)
    # This unrelated patch must never become the surface or internal selection.
    _write_metadata(case / "VTK" / "inlet" / "inlet_500.vtk", 500)
    assert find_legacy_vtk_pair(case) == (internal, surface)


def test_vtk_rejects_mismatched_latest_fields(tmp_path: Path):
    _write_metadata(tmp_path / "VTK" / "case_500.vtk", 500)
    _write_metadata(tmp_path / "VTK" / "case_600.vtk", 600)
    _write_metadata(tmp_path / "VTK" / "aerofoil" / "aerofoil_500.vtk", 500)
    with pytest.raises(ValueError, match="time mismatch"):
        find_legacy_vtk_pair(tmp_path)


def test_vtk_time_is_metadata_not_size_or_mtime(tmp_path: Path):
    old = tmp_path / "VTK" / "case_10.vtk"
    latest = tmp_path / "VTK" / "case_20.vtk"
    _write_metadata(latest, 20)
    _write_metadata(tmp_path / "VTK" / "aerofoil" / "aerofoil_20.vtk", 20)
    _write_metadata(old, 10)
    _write_metadata(tmp_path / "VTK" / "aerofoil" / "aerofoil_10.vtk", 10)
    with old.open("a") as f:
        f.write("# old larger file\n" * 100)
    assert find_legacy_vtk_pair(tmp_path)[0] == latest


def test_polygon_normals_and_force_moment_integration():
    # Four planar walls in OpenFOAM boundary ordering, directed into the body.
    contour = np.array([[1, .1], [0, .1], [0, -.1], [1, -.1]])
    points, cells = [], []
    for a, b in zip(contour, np.roll(contour, -1, axis=0)):
        cells.append(np.arange(len(points), len(points) + 4))
        points.extend([[a[0], 0, a[1]], [b[0], 0, b[1]],
                       [b[0], 1, b[1]], [a[0], 1, a[1]]])
    mesh = VTKMesh(np.array(points), cells)
    centres, area, normals = _surface_geometry(mesh)
    assert np.allclose(normals[:, [0, 2]], [[0, 1], [-1, 0], [0, -1], [1, 0]])
    assert np.allclose(np.sum(normals * area[:, None], axis=0), 0)
    cp = np.array([-1., 0, 1, 0])
    body_traction = np.array([[.01, 0], [0, 0], [.01, 0], [0, 0]])
    result = _integrate_surface(cp, body_traction, normals[:, [0, 2]], area,
                                np.array([1., 0]), np.array([0., 1]), centres[:, [0, 2]])
    assert result == pytest.approx({"cl": 2, "cd": .02, "cm": -.5})


def test_nonfinite_labels_are_not_silently_dropped():
    with pytest.raises(ValueError, match="refusing to discard"):
        _require_finite("pressure", np.array([1., np.nan]))


@pytest.mark.parametrize("tag,actual_model", [
    (None, "kOmegaSSTLM"), ("kOmegaSST", "kOmegaSST"), ("kOmegaSSTLM", "kOmegaSST"),
])
@pytest.mark.parametrize("allow_failed_qc", [False, True])
def test_extraction_rejects_missing_or_mismatched_turbulence_model(
    tmp_path, monkeypatch, tag, actual_model, allow_failed_qc,
):
    metadata = {"flow_convention": "positive_alpha_positive_z_v1",
                **solver_family_metadata("incompressible_steady_rans")}
    if tag is not None:
        metadata["turbulence_model"] = tag
    (tmp_path / "case.json").write_text(json.dumps(metadata))
    (tmp_path / "constant").mkdir()
    (tmp_path / "constant/turbulenceProperties").write_text(
        f"// RASModel ignoredComment;\nRAS {{ RASModel {actual_model}; }}\n")
    monkeypatch.setattr("ao_abupt.extract.evaluate_case", lambda *_: pytest.fail("reject before QC/field access"))
    cfg = {"solver": {"family": "incompressible_steady_rans", "turbulence_model": "kOmegaSSTLM"}}
    with pytest.raises(ValueError, match="turbulence_model"):
        extract_case(tmp_path, tmp_path / "output.npz", cfg, allow_failed_qc=allow_failed_qc)
    assert not (tmp_path / "output.npz").exists()


def test_surface_side_uses_meshed_edges_and_order_is_independent_of_vtk():
    params = CSTParameters(np.full(8, .06), np.full(8, -.17), leading_edge_weight=.67)
    contour = coordinates_from_cst(params, 241)
    # Several mesh faces along each straight segment share one nearest contour
    # point. At the lower nose the exact CST camber would give the wrong side.
    upper_edge, lower_edge = contour[239], contour[241]
    points = np.array([.4 * upper_edge, .2 * upper_edge, .08 * upper_edge,
                       .075 * lower_edge, .15 * lower_edge, .35 * lower_edge])
    lower, upper = surfaces_from_cst(params, points[:, 0])
    assert points[3, 1] > (lower[3] + upper[3]) * .5
    expected = np.array([True] * 3 + [False] * 3)
    for permutation in (np.arange(6), np.arange(5, -1, -1), np.array([4, 2, 0, 5, 1, 3])):
        xy = points[permutation]
        flags, order = surface_layout(contour, xy)
        assert np.array_equal(flags, expected[permutation])
        assert np.array_equal(xy[order], points)
        normals = _body_normals_from_cst(xy, params, flags)
        assert np.array_equal(normals[order, 1] > 0, expected)


def test_surface_layout_follows_each_branch_when_both_have_positive_z():
    contour = np.array([[1., 0.], [.5, .1], [0., 0.], [.5, .04], [1., 0.]])
    xy = np.array([[.9, .008], [.95, .01], [.75, .05], [.85, .012]])
    upper, order = surface_layout(contour, xy)
    assert upper.tolist() == [False, True, True, False]
    assert order.tolist() == [1, 2, 3, 0]
    with pytest.raises(ValueError, match="both upper and lower"):
        surface_layout(contour, xy[upper])
