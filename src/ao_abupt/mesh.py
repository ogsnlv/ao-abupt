from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from .airfoil import write_obj_ribbon
from .config import ensure_project_dirs
from .geometry_catalog import geometry_digest, sha256_file
from .physics import first_cell_height_for_y_plus, geometric_grading_for_first_cell

MAX_ASPECT_RATIO = 100_000

BLOCK_MESH_TEMPLATE = r'''/*--------------------------------*- C++ -*----------------------------------*\
  =========                 |
  \\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox
   \\    /   O peration     | Version: v2512
    \\  /    A nd           |
     \\/     M anipulation  |
\*---------------------------------------------------------------------------*/
FoamFile
{{
    format      ascii;
    class       dictionary;
    location    "system";
    object      blockMeshDict;
}}

domain
{{
    xMax  {x_max:.12g};
    zMax  {z_max:.12g};
    xMin  -{x_min_abs:.12g};
    zMin  -{z_max:.12g};
    yMin  -{y_half:.12g};
    yMax  {y_half:.12g};

    zCells  {radial_cells};
    xUCells {le_cells};
    xMCells {te_cells};
    xDCells {wake_cells};

    zGrading    {radial_grading:.12g};
    xUGrading   {leading_farfield_grading:.12g};
    leadGrading {leading_surface_grading:.12g};
    xMGrading   {trailing_grading:.12g};
    xDGrading   {wake_grading:.12g};
}}

aerofoil
{{
    xLead   0;
    zLead   0;
    xTrail  {chord:.12g};
    zTrail  0;
    xUpper  {x_anchor:.12g};
    zUpper  {z_upper:.12g};

    xLower  $xUpper;
    zLower  {z_lower:.12g};
}}

geometry
{{
    aerofoil
    {{
        type   triSurfaceMesh;
        file   "airfoil.obj";
    }}
    cylinder
    {{
        type   cylinder;
        point1 ({x_anchor:.12g} -1e3 0);
        point2 ({x_anchor:.12g}  1e3 0);
        radius {z_max:.12g};
    }}
}}

vertices
(
    project ({x_anchor:.12g} -{y_half:.12g} -{z_max:.12g}) (cylinder)
    ({chord:.12g} -{y_half:.12g} -{z_max:.12g})
    ({x_max:.12g} -{y_half:.12g} -{z_max:.12g})

    project (-{x_min_abs:.12g} -{y_half:.12g} 0) (cylinder)
    (0 -{y_half:.12g} 0)
    ({chord:.12g} -{y_half:.12g} 0)
    ({x_max:.12g} -{y_half:.12g} 0)

    ({x_anchor:.12g} -{y_half:.12g} {z_lower:.12g})
    ({x_anchor:.12g} -{y_half:.12g} {z_upper:.12g})

    project ({x_anchor:.12g} -{y_half:.12g} {z_max:.12g}) (cylinder)
    project ({chord:.12g} -{y_half:.12g} {z_max:.12g}) (cylinder)
    ({x_max:.12g} -{y_half:.12g} {z_max:.12g})

    project ({x_anchor:.12g} {y_half:.12g} -{z_max:.12g}) (cylinder)
    ({chord:.12g} {y_half:.12g} -{z_max:.12g})
    ({x_max:.12g} {y_half:.12g} -{z_max:.12g})

    project (-{x_min_abs:.12g} {y_half:.12g} 0) (cylinder)
    (0 {y_half:.12g} 0)
    ({chord:.12g} {y_half:.12g} 0)
    ({x_max:.12g} {y_half:.12g} 0)

    ({x_anchor:.12g} {y_half:.12g} {z_lower:.12g})
    ({x_anchor:.12g} {y_half:.12g} {z_upper:.12g})

    project ({x_anchor:.12g} {y_half:.12g} {z_max:.12g}) (cylinder)
    project ({chord:.12g} {y_half:.12g} {z_max:.12g}) (cylinder)
    ({x_max:.12g} {y_half:.12g} {z_max:.12g})
);

blocks
(
    hex ( 7 4 16 19 0 3 15 12)
    ({le_cells} 1 {radial_cells})
    edgeGrading
    (
        {leading_surface_grading:.12g} {leading_surface_grading:.12g}
        {leading_farfield_grading:.12g} {leading_farfield_grading:.12g}
        1 1 1 1
        {radial_grading:.12g} {radial_grading:.12g} {radial_grading:.12g} {radial_grading:.12g}
    )

    hex ( 5 7 19 17 1 0 12 13)
    ({te_cells} 1 {radial_cells})
    simpleGrading ({trailing_grading:.12g} 1 {radial_grading:.12g})

    hex ( 17 18 6 5 13 14 2 1)
    ({wake_cells} 1 {radial_cells})
    simpleGrading ({wake_grading:.12g} 1 {radial_grading:.12g})

    hex ( 20 16 4 8 21 15 3 9)
    ({le_cells} 1 {radial_cells})
    edgeGrading
    (
        {leading_surface_grading:.12g} {leading_surface_grading:.12g}
        {leading_farfield_grading:.12g} {leading_farfield_grading:.12g}
        1 1 1 1
        {radial_grading:.12g} {radial_grading:.12g} {radial_grading:.12g} {radial_grading:.12g}
    )

    hex ( 17 20 8 5 22 21 9 10)
    ({te_cells} 1 {radial_cells})
    simpleGrading ({trailing_grading:.12g} 1 {radial_grading:.12g})

    hex ( 5 6 18 17 10 11 23 22)
    ({wake_cells} 1 {radial_cells})
    simpleGrading ({wake_grading:.12g} 1 {radial_grading:.12g})
);

edges
(
{airfoil_edges}

    project 3 0 (cylinder)
    project 3 9 (cylinder)
    project 15 12 (cylinder)
    project 15 21 (cylinder)
);

boundary
(
    aerofoil
    {{
        type wall;
        faces
        (
            (4 7 19 16)
            (7 5 17 19)
            (5 8 20 17)
            (8 4 16 20)
        );
    }}

    inlet
    {{
        type patch;
        inGroups (freestream);
        faces
        (
            (3 0 12 15)
            (0 1 13 12)
            (1 2 14 13)
            (11 10 22 23)
            (10 9 21 22)
            (9 3 15 21)
        );
    }}

    outlet
    {{
        type patch;
        inGroups (freestream);
        faces
        (
            (2 6 18 14)
            (6 11 23 18)
        );
    }}

    back
    {{
        type empty;
        faces
        (
            (3 4 7 0)
            (7 5 1 0)
            (5 6 2 1)
            (3 9 8 4)
            (9 10 5 8)
            (10 11 6 5)
        );
    }}

    front
    {{
        type empty;
        faces
        (
            (15 16 19 12)
            (19 17 13 12)
            (17 18 14 13)
            (15 16 20 21)
            (20 17 22 21)
            (17 18 23 22)
        );
    }}
);
'''


EXTRUDE_TEMPLATE = r'''FoamFile
{{
    format      ascii;
    class       dictionary;
    location    "system";
    object      extrudeMeshDict;
}}
constructFrom patch;
sourceCase "$FOAM_CASE";
sourcePatches (back);
exposedPatchName front;
extrudeModel  plane;
thickness     {thickness:.12g};
flipNormals false;
mergeFaces false;
'''


def _surface_values(contour: np.ndarray, x_anchor: float) -> tuple[float, float]:
    le_index = int(np.argmin(contour[:, 0]))
    upper = contour[: le_index + 1]
    lower = contour[le_index:]
    upper_order = np.argsort(upper[:, 0])
    lower_order = np.argsort(lower[:, 0])
    zu = float(np.interp(x_anchor, upper[upper_order, 0], upper[upper_order, 1]))
    zl = float(np.interp(x_anchor, lower[lower_order, 0], lower[lower_order, 1]))
    return zu, zl


def _check_mesh_metrics(
    log_text: str, max_non_orthogonality: float,
) -> dict[str, Any]:
    """Validate a high-aspect-ratio wall-resolved 2D mesh.

    OpenFOAM's generic geometry check hard-codes aspect ratio <= 1000 and
    determinant >= 0.001. Those bounds are not appropriate for the sub-micron
    wall-normal cells required here. We retain the measurements but require a
    strictly positive determinant and enforce the topology/interpolation checks.
    """

    patterns = {
        "max_aspect_ratio": r"Max aspect ratio:\s*([0-9.eE+-]+)",
        "max_non_orthogonality": r"Mesh non-orthogonality Max:\s*([0-9.eE+-]+)",
        "max_skewness": r"Max skewness =\s*([0-9.eE+-]+)",
        "min_determinant": r"Cell determinant \(wellposedness\) : minimum:\s*([0-9.eE+-]+)",
        "min_face_weight": r"Face interpolation weight : minimum:\s*([0-9.eE+-]+)",
        "min_volume_ratio": r"Face volume ratio : minimum:\s*([0-9.eE+-]+)",
    }
    metrics: dict[str, float] = {}
    for name, pattern in patterns.items():
        match = re.search(pattern, log_text)
        if match is None:
            raise RuntimeError(f"checkMesh did not report {name}")
        metrics[name] = float(match.group(1))

    failures: list[str] = []
    if not re.search(r"\bEnd\s*$", log_text):
        failures.append("incomplete checkMesh log")
    if not all(np.isfinite(value) for value in metrics.values()):
        failures.append("nonfinite mesh metrics")
    if metrics["max_skewness"] > 2.0:
        failures.append(f"skewness {metrics['max_skewness']:.3g} > 2")
    if metrics["max_non_orthogonality"] > max_non_orthogonality:
        failures.append(
            f"non-orthogonality {metrics['max_non_orthogonality']:.3g} > "
            f"{max_non_orthogonality:.3g}"
        )
    determinant_floor, aspect_limit = 1e-12, MAX_ASPECT_RATIO
    if metrics["min_determinant"] < determinant_floor:
        failures.append(f"determinant {metrics['min_determinant']:.3g} < {determinant_floor:g}")
    if metrics["max_aspect_ratio"] > aspect_limit:
        failures.append(f"aspect ratio {metrics['max_aspect_ratio']:.3g} > {aspect_limit:g}")
    if "2 solution (non-empty) directions (1 0 1)" not in log_text:
        failures.append("wall_resolved_2d policy requires a 2D x-z mesh")
    generic_failures = re.findall(r"^\s*\*\*\*(.+)$", log_text, flags=re.MULTILINE)
    permitted = ("High aspect ratio cells found", "Cells with small determinant")
    unhandled = [line.strip() for line in generic_failures if not line.strip().startswith(permitted)]
    failures.extend(unhandled)
    failed_count = re.search(r"Failed (\d+) mesh checks", log_text)
    if failed_count and int(failed_count.group(1)) != len(generic_failures):
        failures.append("unclassified failed mesh checks")
    if metrics["min_face_weight"] < 0.05:
        failures.append(f"face weight {metrics['min_face_weight']:.3g} < 0.05")
    if metrics["min_volume_ratio"] < 0.01:
        failures.append(f"volume ratio {metrics['min_volume_ratio']:.3g} < 0.01")

    forbidden_reports = {
        "concave cells": r"Concave cells",
        "negative volume cells": r"negative volume",
        "negative face pyramids": r"negative pyramid",
        "invalid cell topology": r"cells with two internal faces",
    }
    for label, pattern in forbidden_reports.items():
        if re.search(pattern, log_text, flags=re.IGNORECASE):
            failures.append(label)

    if failures:
        raise RuntimeError("Mesh quality validation failed: " + "; ".join(failures))
    metrics["generic_check_failures"] = [line.strip() for line in generic_failures]
    metrics["policy"] = "wall_resolved_2d"
    return metrics


def _mesh_signature(cfg: dict[str, Any]) -> str:
    payload = {"mesh_algorithm": "explicit_surface_polylines_v2", "mesh": cfg["mesh"], "chord_m": cfg["sampling"]["thermodynamic_state"]["chord_m"],
               "maximum_reynolds": cfg["sampling"]["reynolds"][1]}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _airfoil_polyline_edges(contour: np.ndarray, chord: float, anchor: float, y_half: float) -> str:
    """Keep upper/lower edges on their own branch, including cambered thin TEs.

    Nearest projection onto the entire foil can jump to the opposite branch,
    folding faces near the leading/trailing edge. Explicit polylines preserve
    the canonical CST contour used for the mesh and the model.
    """
    le = int(np.argmin(contour[:, 0]))
    upper = contour[:le + 1][::-1]
    lower = contour[le:]
    edges = []
    for y, vertices in ((-y_half, (4, 7, 8, 5)), (y_half, (16, 19, 20, 17))):
        leading, lower_mid, upper_mid, trailing = vertices
        for surface, mid in ((lower, lower_mid), (upper, upper_mid)):
            for a, b, lo, hi in ((leading, mid, 0., anchor), (mid, trailing, anchor, 1.)):
                points = surface[(surface[:, 0] > lo) & (surface[:, 0] < hi)]
                coordinates = "\n".join(f"        ({x * chord:.15g} {y:.15g} {z * chord:.15g})" for x, z in points)
                edges.append(f"    polyLine {a} {b}\n    (\n{coordinates}\n    )")
    return "\n".join(edges)


def render_mesh_case(
    airfoil_dir: Path,
    mesh_dir: Path,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    mesh_cfg = cfg["mesh"]
    thermo = cfg["sampling"]["thermodynamic_state"]
    chord = float(thermo["chord_m"])
    contour = np.load(airfoil_dir / "geometry.npz")["contour"]
    x_anchor_over_c = float(mesh_cfg["mesh_anchor_x_over_c"])
    z_upper_over_c, z_lower_over_c = _surface_values(contour, x_anchor_over_c)

    max_re = float(cfg["sampling"]["reynolds"][1])
    first_cell = first_cell_height_for_y_plus(
        reynolds=max_re,
        chord_m=chord,
        target_y_plus=float(mesh_cfg["target_y_plus"]),
        safety_factor=float(mesh_cfg["first_cell_safety_factor"]),
    )
    # The six-block topology uses a circular upstream/normal far field. The
    # actual radius is therefore the larger of the requested upstream and
    # normal extents. The downstream rectangle remains independent.
    farfield_radius_chords = max(
        float(mesh_cfg["domain_upstream_chords"]),
        float(mesh_cfg["domain_normal_chords"]),
    )
    radial_length = farfield_radius_chords * chord
    radial_cells = int(mesh_cfg["radial_cells"])
    expansion, radial_grading = geometric_grading_for_first_cell(
        radial_length, radial_cells, first_cell
    )

    mesh_dir.mkdir(parents=True, exist_ok=True)
    (mesh_dir / "system").mkdir(exist_ok=True)
    (mesh_dir / "constant" / "geometry").mkdir(parents=True, exist_ok=True)
    scaled_contour = contour * chord
    y_half = max(0.1 * chord, 5.0 * float(mesh_cfg["extrusion_thickness_m"]))
    write_obj_ribbon(
        mesh_dir / "constant" / "geometry" / "airfoil.obj",
        scaled_contour,
        span_thickness=2.4 * y_half,
    )

    le_cells = max(
        int(mesh_cfg["surface_cells_upper_le"]), int(mesh_cfg["surface_cells_lower_le"])
    )
    te_cells = max(
        int(mesh_cfg["surface_cells_upper_te"]), int(mesh_cfg["surface_cells_lower_te"])
    )
    block_dict = BLOCK_MESH_TEMPLATE.format(
        x_max=float(mesh_cfg["domain_downstream_chords"]) * chord,
        x_min_abs=radial_length,
        z_max=radial_length,
        y_half=y_half,
        radial_cells=radial_cells,
        le_cells=le_cells,
        te_cells=te_cells,
        wake_cells=int(mesh_cfg["wake_cells"]),
        radial_grading=radial_grading,
        leading_surface_grading=float(mesh_cfg["leading_surface_grading"]),
        leading_farfield_grading=float(mesh_cfg["leading_farfield_grading"]),
        trailing_grading=float(mesh_cfg["trailing_grading"]),
        wake_grading=float(mesh_cfg["wake_grading"]),
        chord=chord,
        x_anchor=x_anchor_over_c * chord,
        z_upper=z_upper_over_c * chord,
        z_lower=z_lower_over_c * chord,
        airfoil_edges=_airfoil_polyline_edges(contour, chord, x_anchor_over_c, y_half),
    )
    (mesh_dir / "system" / "blockMeshDict").write_text(block_dict, encoding="utf-8")
    (mesh_dir / "system" / "extrudeMeshDict").write_text(
        EXTRUDE_TEMPLATE.format(thickness=float(mesh_cfg["extrusion_thickness_m"])),
        encoding="utf-8",
    )
    (mesh_dir / "system" / "controlDict").write_text(
        """FoamFile
{
    format      ascii;
    class       dictionary;
    location    "system";
    object      controlDict;
}

application     extrudeMesh;
startFrom       latestTime;
startTime       0;
stopAt          endTime;
endTime         1;
deltaT          1;
writeControl    timeStep;
writeInterval   1;
purgeWrite      0;
writeFormat     binary;
writePrecision  10;
writeCompression off;
timeFormat      general;
timePrecision   10;
runTimeModifiable true;
""",
        encoding="utf-8",
    )
    (mesh_dir / "system" / "fvSchemes").write_text(
        """FoamFile
{
    format      ascii;
    class       dictionary;
    location    "system";
    object      fvSchemes;
}

ddtSchemes {}
gradSchemes {}
divSchemes {}
laplacianSchemes {}
interpolationSchemes {}
snGradSchemes {}
""",
        encoding="utf-8",
    )
    (mesh_dir / "system" / "fvSolution").write_text(
        """FoamFile
{
    format      ascii;
    class       dictionary;
    location    "system";
    object      fvSolution;
}
""",
        encoding="utf-8",
    )

    allmesh = """#!/bin/sh
set -e
cd "${0%/*}" || exit 1
. "$WM_PROJECT_DIR/bin/tools/RunFunctions"
runApplication blockMesh
runApplication transformPoints -scale "(1 0 1)"
runApplication extrudeMesh
runApplication checkMesh -allGeometry -allTopology
"""
    (mesh_dir / "Allmesh").write_text(allmesh, encoding="utf-8")
    (mesh_dir / "Allmesh").chmod(0o755)
    (mesh_dir / "Allclean").write_text(
        "#!/bin/sh\ncd \"${0%/*}\" || exit 1\nrm -rf constant/polyMesh log.*\n",
        encoding="utf-8",
    )
    (mesh_dir / "Allclean").chmod(0o755)

    parameters = {
        "configuration_sha256": _mesh_signature(cfg),
        "geometry_sha256": geometry_digest(contour),
        "block_mesh_sha256": sha256_file(mesh_dir / "system" / "blockMeshDict"),
        "check_mesh_accepted": False,
        "airfoil_id": airfoil_dir.name,
        "chord_m": chord,
        "target_first_cell_height_m": first_cell,
        "radial_cell_expansion_ratio": expansion,
        "radial_overall_grading": radial_grading,
        "radial_cells": radial_cells,
        "leading_surface_grading": float(mesh_cfg["leading_surface_grading"]),
        "leading_farfield_grading": float(mesh_cfg["leading_farfield_grading"]),
        "trailing_grading": float(mesh_cfg["trailing_grading"]),
        "wake_grading": float(mesh_cfg["wake_grading"]),
        "farfield_radius_chords": farfield_radius_chords,
        "estimated_2d_cells": 2
        * radial_cells
        * (le_cells + te_cells + int(mesh_cfg["wake_cells"])),
        "mesh_anchor": {
            "x_over_c": x_anchor_over_c,
            "z_upper_over_c": z_upper_over_c,
            "z_lower_over_c": z_lower_over_c,
        },
    }
    (mesh_dir / "mesh_parameters.json").write_text(
        json.dumps(parameters, indent=2, sort_keys=True), encoding="utf-8"
    )
    return parameters


def _mesh_files(mesh_dir: Path) -> dict[str, str]:
    poly = mesh_dir / "constant/polyMesh"
    return {name: sha256_file(poly / name) for name in ("boundary", "faces", "neighbour", "owner", "points")}


def build_meshes(cfg: dict[str, Any], execute: bool = False, overwrite: bool = False,
                 airfoil_ids: set[str] | None = None, timeout_seconds: float = 300,
                 stopped: Callable[[], bool] | None = None) -> list[Path]:
    paths = ensure_project_dirs(cfg)
    airfoil_dirs = sorted(path.parent for path in paths["airfoils"].glob("*/metadata.json"))
    if airfoil_ids is not None:
        airfoil_dirs = [path for path in airfoil_dirs if path.name in airfoil_ids]
    if not airfoil_dirs:
        raise FileNotFoundError("No prepared airfoils found")
    if execute and shutil.which("blockMesh") is None:
        raise RuntimeError(
            "blockMesh is not on PATH. Source OpenCFD OpenFOAM v2512 before using --execute."
        )

    completed: list[Path] = []
    for airfoil_dir in airfoil_dirs:
        mesh_dir = paths["meshes"] / airfoil_dir.name
        if overwrite and mesh_dir.exists():
            shutil.rmtree(mesh_dir)
        if not mesh_dir.exists() or not (mesh_dir / "system" / "blockMeshDict").exists():
            render_mesh_case(airfoil_dir, mesh_dir, cfg)
        elif execute:
            prior = json.loads((mesh_dir / "mesh_parameters.json").read_text())
            with np.load(airfoil_dir / "geometry.npz") as source:
                shape = geometry_digest(source["contour"])
            if (prior.get("configuration_sha256") != _mesh_signature(cfg)
                    or prior.get("geometry_sha256") != shape
                    or prior.get("block_mesh_sha256") != sha256_file(mesh_dir / "system/blockMeshDict")):
                raise RuntimeError(f"Mesh configuration changed for {airfoil_dir.name}; use a new work root or explicit --overwrite")
            if prior.get("check_mesh_accepted") is True:
                metrics = _check_mesh_metrics((mesh_dir / "log.checkMesh").read_text(),
                                              float(cfg["mesh"]["check_mesh_max_non_orthogonality"]))
                if prior.get("check_mesh") != metrics or prior.get("poly_mesh_sha256") != _mesh_files(mesh_dir):
                    raise RuntimeError(f"Accepted mesh changed on disk: {mesh_dir}")
                completed.append(mesh_dir)
                continue
        if execute:
            # RunFunctions skips a stage whenever its log exists, even on a
            # killed process. Only retry unaccepted stages from a clean grid.
            for stage in ("blockMesh", "transformPoints", "extrudeMesh", "checkMesh"):
                (mesh_dir / f"log.{stage}").unlink(missing_ok=True)
            if (mesh_dir / "constant/polyMesh").is_dir():
                shutil.rmtree(mesh_dir / "constant/polyMesh")
            deadline = time.monotonic() + timeout_seconds
            process = subprocess.Popen(["./Allmesh"], cwd=mesh_dir, text=True,
                                       stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                       start_new_session=True)
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or (stopped is not None and stopped()):
                    from .runner import terminate_session
                    terminate_session(process.pid)
                    stdout, stderr = process.communicate()
                    (mesh_dir / "mesh_build.stdout.log").write_text(stdout)
                    (mesh_dir / "mesh_build.stderr.log").write_text(stderr)
                    reason = f"exceeded {timeout_seconds:g}s" if remaining <= 0 else "interrupted"
                    raise RuntimeError(f"Mesh generation {reason}: {mesh_dir}")
                try:
                    stdout, stderr = process.communicate(timeout=min(remaining, 1.0))
                    break
                except subprocess.TimeoutExpired:
                    continue
            (mesh_dir / "mesh_build.stdout.log").write_text(stdout, encoding="utf-8")
            (mesh_dir / "mesh_build.stderr.log").write_text(stderr, encoding="utf-8")
            if process.returncode != 0:
                raise RuntimeError(f"Mesh generation failed for {airfoil_dir.name}; see {mesh_dir}")
            check_log = mesh_dir / "log.checkMesh"
            metrics = _check_mesh_metrics(
                check_log.read_text(encoding="utf-8", errors="replace"),
                float(cfg["mesh"]["check_mesh_max_non_orthogonality"]),
            )
            parameters_path = mesh_dir / "mesh_parameters.json"
            parameters = json.loads(parameters_path.read_text(encoding="utf-8"))
            parameters["check_mesh"] = metrics
            parameters["poly_mesh_sha256"] = _mesh_files(mesh_dir)
            parameters["check_mesh_accepted"] = True
            parameters["mesh_quality_policy"] = metrics["policy"]
            temporary = parameters_path.with_suffix(".tmp")
            temporary.write_text(
                json.dumps(parameters, indent=2, sort_keys=True), encoding="utf-8"
            )
            temporary.replace(parameters_path)
        completed.append(mesh_dir)
    return completed
