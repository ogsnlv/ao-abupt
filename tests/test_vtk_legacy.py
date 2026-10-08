from pathlib import Path

import numpy as np

from aerofoam_upt.vtk_legacy import read_legacy_vtk


def test_read_ascii_legacy_vtk(tmp_path: Path):
    path = tmp_path / "sample.vtk"
    path.write_text(
        """# vtk DataFile Version 2.0
sample
ASCII
DATASET UNSTRUCTURED_GRID
POINTS 4 float
0 0 0  1 0 0  1 1 0  0 1 0
CELLS 1 5
4 0 1 2 3
CELL_TYPES 1
9
CELL_DATA 1
FIELD attributes 3
p 1 1 float
101325
U 3 1 float
10 0 2
vorticity 3 1 float
0 3 0
POINT_DATA 4
SCALARS yPlus float 1
LOOKUP_TABLE default
1 2 3 4
""",
        encoding="utf-8",
    )
    mesh = read_legacy_vtk(path)
    assert mesh.points.shape == (4, 3)
    assert len(mesh.cells) == 1
    assert np.isclose(mesh.cell_data["p"][0], 101325)
    assert mesh.cell_data["U"].shape == (1, 3)
    assert mesh.point_data["yPlus"].shape == (4,)
