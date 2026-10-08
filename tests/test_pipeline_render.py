import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from aerofoam_upt.case import create_cases
from aerofoam_upt.config import load_config
from aerofoam_upt.doe import generate_manifest
from aerofoam_upt.mesh import build_meshes
from aerofoam_upt.prepare import prepare_airfoils


def test_render_pipeline_without_openfoam(tmp_path: Path):
    template = Path(__file__).resolve().parents[1] / "config" / "workflow.example.yaml"
    cfg_data = yaml.safe_load(template.read_text())
    cfg_data["project"]["root"] = str(tmp_path / "work")
    cfg_data["airfoils"]["input_dir"] = str(tmp_path / "empty")
    cfg_data["airfoils"]["naca_codes"] = ["0012", "2412"]
    cfg_data["sampling"]["cases_per_airfoil"] = 4
    cfg_data["solver"]["linear_tolerance"] = 1e-10
    cfg_data["solver"]["linear_rel_tol"] = 0.01
    cfg_data["solver"]["pressure_smoother"] = "DICGaussSeidel"
    cfg_data["solver"]["n_non_orthogonal_correctors"] = 1
    cfg_data["solver"]["relaxation_factors"] = {"p": 0.3, "rho": 0.1, "U": 0.7}
    cfg_data["sampling"]["thermodynamic_state"]["pressure_bounds_Pa"] = [100.0, 2.0e6]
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

    create_cases(cfg, limit=2)
    updated = pd.read_csv(manifest)
    created = updated[updated["status"] == "case_created"]
    assert len(created) == 2
    case_dir = Path(created.iloc[0]["case_dir"])
    assert (case_dir / "0" / "U").exists()
    assert "kOmegaSSTLM" in (case_dir / "constant" / "turbulenceProperties").read_text()
    assert (case_dir / "constant" / "thermophysicalProperties").exists()
    assert "application     rhoSimpleFoam;" in (
        case_dir / "system" / "controlDict"
    ).read_text()
    assert "type            solverInfo;" in (case_dir / "system" / "functions").read_text()
    assert "forceCoeffs" in (case_dir / "system" / "functions").read_text()
    assert "limitTemperature" in (case_dir / "system" / "fvOptions").read_text()
    case_metadata = json.loads((case_dir / "case.json").read_text())
    assert case_metadata["turbulence_model"] == "kOmegaSSTLM"
    assert case_metadata["flow_convention"] == "positive_alpha_positive_z_v1"
    assert case_metadata["extrusion_thickness_m"] == cfg["mesh"]["extrusion_thickness_m"]
    assert "-legacy -ascii" in (case_dir / "Allrun").read_text()
    assert (case_dir / "system" / "fvSolution").read_text().count("tolerance       1e-10;") == 2
    solution = (case_dir / "system" / "fvSolution").read_text()
    assert "smoother        DICGaussSeidel;" in solution
    assert "nNonOrthogonalCorrectors 1;" in solution
    assert "rho             0.1;" in solution

    # Replaying rendering must not demote already accepted training samples.
    first_id = str(created.iloc[0]["case_id"])
    updated.loc[updated.case_id == first_id, "status"] = "extracted"
    updated.to_csv(manifest, index=False)
    create_cases(cfg, case_ids={first_id})
    replay = pd.read_csv(manifest)
    assert replay.loc[replay.case_id == first_id, "status"].item() == "extracted"
    next_id = str(replay.loc[replay.status == "planned", "case_id"].iloc[0])
    create_cases(cfg, case_ids={next_id})
    replay = pd.read_csv(manifest)
    assert (replay.status == "case_created").sum() == 2
    assert replay.loc[replay.case_id == next_id, "status"].item() == "case_created"

    case_metadata["turbulence_model"] = "kOmegaSST"
    (case_dir / "case.json").write_text(json.dumps(case_metadata))
    with pytest.raises(ValueError, match="differs"):
        create_cases(cfg, case_ids={first_id})
    case_metadata["turbulence_model"] = cfg["solver"]["turbulence_model"]

    # An old sign convention cannot be reused simply because its case ID matches.
    case_metadata.pop("flow_convention")
    (case_dir / "case.json").write_text(json.dumps(case_metadata))
    with pytest.raises(ValueError, match="flow convention differs"):
        create_cases(cfg, case_ids={first_id})
