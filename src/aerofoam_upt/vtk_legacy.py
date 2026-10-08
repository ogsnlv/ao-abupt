from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class VTKMesh:
    points: np.ndarray
    cells: list[np.ndarray]
    cell_data: dict[str, np.ndarray] = field(default_factory=dict)
    point_data: dict[str, np.ndarray] = field(default_factory=dict)


_FLOAT_TYPES = {
    "float",
    "double",
    "float32",
    "float64",
}


def legacy_vtk_time(path: str | Path) -> float:
    """Read foamToVTK's time metadata, never filesystem modification time."""
    path = Path(path)
    with path.open("rb") as stream:
        header = stream.read(4096).decode("ascii", errors="replace")
    match = re.search(r"\bTimeValue\s+1\s+1\s+\w+\s+([-+0-9.eE]+)", header)
    if match is None:
        raise ValueError(f"Missing TimeValue metadata in legacy VTK: {path}")
    value = float(match.group(1))
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"Invalid exported solution time {value}: {path}")
    return value


def find_legacy_vtk_pair(case_dir: str | Path) -> tuple[Path, Path]:
    """Identify the latest matching internal/aerofoil export unambiguously.

    Match boundary names relative to VTK, because the project or an ancestor
    directory can itself contain the word 'airfoil'. Never choose by file size.
    """
    vtk_dir = Path(case_dir) / "VTK"
    internal: dict[float, Path] = {}
    surface: dict[float, Path] = {}
    for path in sorted(vtk_dir.rglob("*.vtk")):
        relative = path.relative_to(vtk_dir)
        boundary = any(part.lower() in {"aerofoil", "airfoil"}
                       for part in relative.parts[:-1])
        boundary = boundary or bool(re.match(r"^(?:aerofoil|airfoil)(?:_|$)", path.stem))
        is_internal = len(relative.parts) == 1 and not boundary
        is_internal = is_internal or path.stem.lower() == "internal"
        if not boundary and not is_internal:
            continue
        time = legacy_vtk_time(path)
        collection = surface if boundary else internal
        if time in collection:
            raise ValueError(f"Ambiguous VTK exports at time {time}: {collection[time]}, {path}")
        collection[time] = path
    if not internal or not surface:
        raise FileNotFoundError(f"Missing internal or aerofoil legacy VTK export in {vtk_dir}")
    latest_internal, latest_surface = max(internal), max(surface)
    if latest_internal != latest_surface:
        raise ValueError(f"VTK time mismatch: internal={latest_internal}, surface={latest_surface}")
    return internal[latest_internal], surface[latest_surface]


def _is_int_token(token: str) -> bool:
    try:
        int(token)
        return True
    except ValueError:
        return False


def _read_numbers(tokens: list[str], start: int, count: int, dtype: str) -> tuple[np.ndarray, int]:
    end = start + count
    if end > len(tokens):
        raise ValueError("Unexpected end of VTK file while reading numeric values")
    values = tokens[start:end]
    if dtype.lower() in _FLOAT_TYPES:
        array = np.asarray([float(value) for value in values], dtype=np.float64)
    else:
        array = np.asarray([int(float(value)) for value in values], dtype=np.int64)
    return array, end


def read_legacy_vtk(path: str | Path) -> VTKMesh:
    """Read the ASCII legacy VTK subset written by OpenFOAM's ``foamToVTK``.

    Supported geometry sections: UNSTRUCTURED_GRID/POLYDATA points and the old
    CELLS/POLYGONS connectivity format. Supported attributes: FIELD, SCALARS,
    VECTORS, NORMALS, and TENSORS for CELL_DATA or POINT_DATA.
    """
    path = Path(path)
    raw = path.read_bytes()
    # The workflow explicitly invokes foamToVTK -ascii. Fail clearly on binary
    # output instead of returning corrupt values.
    header = raw[:512].decode("latin-1", errors="replace")
    if "BINARY" in header.upper():
        raise ValueError(
            f"Binary legacy VTK is not supported by the built-in parser: {path}. "
            "Set postprocess.vtk_ascii=true or install/use meshio."
        )
    text = raw.decode("utf-8", errors="replace")
    tokens = text.split()
    try:
        dataset_index = next(i for i, token in enumerate(tokens) if token.upper() == "DATASET")
    except StopIteration as exc:
        raise ValueError(f"No DATASET section found in {path}") from exc

    i = dataset_index + 2  # skip DATASET and dataset type
    points: np.ndarray | None = None
    cells: list[np.ndarray] = []
    cell_data: dict[str, np.ndarray] = {}
    point_data: dict[str, np.ndarray] = {}
    current_data: dict[str, np.ndarray] | None = None
    current_tuples: int | None = None

    while i < len(tokens):
        keyword = tokens[i].upper()

        if keyword == "POINTS":
            n_points = int(tokens[i + 1])
            dtype = tokens[i + 2]
            flat, i = _read_numbers(tokens, i + 3, 3 * n_points, dtype)
            points = flat.reshape(n_points, 3).astype(np.float64)
            continue

        if keyword in {"CELLS", "POLYGONS", "LINES", "VERTICES", "TRIANGLE_STRIPS"}:
            n_cells = int(tokens[i + 1])
            _declared_size = int(tokens[i + 2])
            i += 3
            if i < len(tokens) and tokens[i].upper() == "OFFSETS":
                raise ValueError(
                    "VTK 5.1 OFFSETS/CONNECTIVITY syntax is not supported by the built-in parser"
                )
            parsed: list[np.ndarray] = []
            for _ in range(n_cells):
                n_vertices = int(tokens[i])
                connectivity, i = _read_numbers(tokens, i + 1, n_vertices, "int")
                parsed.append(connectivity.astype(np.int64))
            cells.extend(parsed)
            continue

        if keyword == "CELL_TYPES":
            count = int(tokens[i + 1])
            _, i = _read_numbers(tokens, i + 2, count, "int")
            continue

        if keyword == "CELL_DATA":
            current_tuples = int(tokens[i + 1])
            current_data = cell_data
            i += 2
            continue

        if keyword == "POINT_DATA":
            current_tuples = int(tokens[i + 1])
            current_data = point_data
            i += 2
            continue

        if keyword == "FIELD":
            if current_data is None:
                # Top-level FieldData may contain metadata not attached to cells.
                current_data = {}
                current_tuples = None
            n_arrays = int(tokens[i + 2])
            i += 3
            for _ in range(n_arrays):
                name = tokens[i]
                n_components = int(tokens[i + 1])
                n_tuples = int(tokens[i + 2])
                dtype = tokens[i + 3]
                flat, i = _read_numbers(tokens, i + 4, n_components * n_tuples, dtype)
                array = flat.reshape(n_tuples, n_components)
                if n_components == 1:
                    array = array[:, 0]
                current_data[name] = array
            continue

        if keyword == "SCALARS":
            if current_data is None or current_tuples is None:
                raise ValueError("SCALARS encountered before CELL_DATA/POINT_DATA")
            name = tokens[i + 1]
            dtype = tokens[i + 2]
            i += 3
            n_components = 1
            if i < len(tokens) and _is_int_token(tokens[i]):
                n_components = int(tokens[i])
                i += 1
            if i < len(tokens) and tokens[i].upper() == "LOOKUP_TABLE":
                i += 2  # keyword + table name
            flat, i = _read_numbers(tokens, i, current_tuples * n_components, dtype)
            array = flat.reshape(current_tuples, n_components)
            current_data[name] = array[:, 0] if n_components == 1 else array
            continue

        if keyword in {"VECTORS", "NORMALS"}:
            if current_data is None or current_tuples is None:
                raise ValueError(f"{keyword} encountered before CELL_DATA/POINT_DATA")
            name = tokens[i + 1]
            dtype = tokens[i + 2]
            flat, i = _read_numbers(tokens, i + 3, current_tuples * 3, dtype)
            current_data[name] = flat.reshape(current_tuples, 3)
            continue

        if keyword == "TENSORS":
            if current_data is None or current_tuples is None:
                raise ValueError("TENSORS encountered before CELL_DATA/POINT_DATA")
            name = tokens[i + 1]
            dtype = tokens[i + 2]
            flat, i = _read_numbers(tokens, i + 3, current_tuples * 9, dtype)
            current_data[name] = flat.reshape(current_tuples, 3, 3)
            continue

        # LOOKUP_TABLE, METADATA, INFORMATION, and title text are either handled
        # above or irrelevant to the extracted OpenFOAM fields.
        i += 1

    if points is None:
        raise ValueError(f"No POINTS section found in {path}")
    if not cells:
        raise ValueError(f"No cells/polygons found in {path}")
    if not np.all(np.isfinite(points)):
        raise ValueError(f"Non-finite VTK coordinates in {path}")
    for cell in cells:
        if not len(cell) or np.any(cell < 0) or np.any(cell >= len(points)):
            raise ValueError(f"Invalid VTK connectivity in {path}")
    for association, arrays, count in (("cell", cell_data, len(cells)),
                                       ("point", point_data, len(points))):
        for name, values in arrays.items():
            if len(values) != count or not np.all(np.isfinite(values)):
                raise ValueError(f"Invalid/non-finite VTK {association} field {name!r} in {path}")
    return VTKMesh(points=points, cells=cells, cell_data=cell_data, point_data=point_data)
