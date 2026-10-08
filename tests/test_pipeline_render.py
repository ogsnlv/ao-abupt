import json
from pathlib import Path

import pandas as pd
import yaml

from aerofoam_upt.case import render_case
from aerofoam_upt.config import load_config, read_config
from aerofoam_upt.doe import generate_manifest
from aerofoam_upt.mesh import build_meshes
from aerofoam_upt.prepare import prepare_airfoils


def test_render_pipeline_without_openfoam(tmp_path: Path):
    template = Path(__file__).resolve().parents[1] / "config" / "workflow.example.yaml"
    cfg_data = read_config(template)
    cfg_data["project"]["root"] = str(tmp_path / "work")
    cfg_data["airfoils"]["input_dir"] = str(tmp_path / "empty")
    cfg_data["airfoils"]["naca_codes"] = ["0012", "2412"]
    cfg_data["sampling"]["cases_per_airfoil"] = 4
    cfg_data["solver"]["linear_tolerance"] = 1e-10
    cfg_data["solver"]["linear_rel_tol"] = 0.01
    cfg_data["solver"]["pressure_smoother"] = "DICGaussSeidel"
    cfg_data["solver"]["n_non_orthogonal_correctors"] = 1
    cfg_data["solver"]["relaxation_factors"] = {"p": 0.2, "U": 0.7}
    config_path = tmp_path / "workflow.yaml"
    config_path.write_text(yaml.safe_dump(cfg_data), encoding="utf-8")
    cfg = load_config(config_path)

    airfoil_index = prepare_airfoils(cfg)
    assert len(pd.read_csv(airfoil_index)) == 2
    manifest = generate_manifest(cfg)
    cases = pd.read_csv(manifest)
    assert len(cases) == 8

    mesh_dirs = build_meshes(cfg, execute=False)
    assert len(mesh_dirs) == 2
    assert all((path / "system" / "blockMeshDict").exists() for path in mesh_dirs)
    assert all((path / "system" / "controlDict").exists() for path in mesh_dirs)
    assert all((path / "system" / "fvSchemes").exists() for path in mesh_dirs)
    assert all((path / "system" / "fvSolution").exists() for path in mesh_dirs)

    row = cases.iloc[0].to_dict()
    case_dir = tmp_path / "work/cases" / row["case_id"]
    render_case(row, case_dir, tmp_path / "work/meshes" / row["airfoil_id"], cfg)
    assert (case_dir / "0" / "U").exists()
    assert "kOmegaSSTLM" in (case_dir / "constant" / "turbulenceProperties").read_text()
    assert (case_dir / "constant" / "transportProperties").exists()
    assert "application     simpleFoam;" in (
        case_dir / "system" / "controlDict"
    ).read_text()
    assert "type            solverInfo;" in (case_dir / "system" / "functions").read_text()
    assert "forceCoeffs" in (case_dir / "system" / "functions").read_text()
    case_metadata = json.loads((case_dir / "case.json").read_text())
    assert case_metadata["turbulence_model"] == "kOmegaSSTLM"
    assert case_metadata["flow_convention"] == "positive_alpha_positive_z_v1"
    assert case_metadata["extrusion_thickness_m"] == cfg["mesh"]["extrusion_thickness_m"]
    assert "-legacy -ascii" in (case_dir / "Allrun").read_text()
    assert (case_dir / "system" / "fvSolution").read_text().count("tolerance       1e-10;") == 3  # p, omega, regex group
    solution = (case_dir / "system" / "fvSolution").read_text()
    assert "smoother        DICGaussSeidel;" in solution
    assert "nNonOrthogonalCorrectors 1;" in solution
    assert "p               0.2;" in solution
