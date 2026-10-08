"""Re-running CLI steps after an interruption must not lose or poison cases."""
import json

import pandas as pd

from aerofoam_upt import case as case_module
from aerofoam_upt import extract
from aerofoam_upt.config import ensure_project_dirs
from aerofoam_upt.physics import FLOW_CONVENTION, solver_family_metadata

CFG_SOLVER = {"family": "incompressible_steady_rans", "turbulence_model": "kOmegaSSTLM"}


def test_create_cases_marks_cases_rendered_before_an_interruption(tmp_path):
    cfg = {"project": {"root": str(tmp_path)}, "solver": CFG_SOLVER}
    paths = ensure_project_dirs(cfg)
    pd.DataFrame([{"case_id": "c1", "airfoil_id": "a1", "split": "train", "status": "planned"}]).to_csv(
        paths["manifests"] / "cases.csv", index=False)
    (paths["cases"] / "c1").mkdir()
    (paths["cases"] / "c1" / "case.json").write_text(json.dumps({
        "case_id": "c1", "airfoil_id": "a1", "flow_convention": FLOW_CONVENTION,
        "turbulence_model": "kOmegaSSTLM", **solver_family_metadata(CFG_SOLVER["family"])}))
    case_module.create_cases(cfg)
    assert pd.read_csv(paths["manifests"] / "cases.csv").status.tolist() == ["case_created"]


def test_extract_with_failed_qc_skips_cases_that_never_ran(tmp_path, monkeypatch):
    cfg = {"project": {"root": str(tmp_path)}, "solver": CFG_SOLVER}
    paths = ensure_project_dirs(cfg)
    pd.DataFrame([
        {"case_id": "c1", "split": "train", "status": "planned", "case_dir": None},
        {"case_id": "c2", "split": "train", "status": "failed", "case_dir": str(paths["cases"] / "c2")},
    ]).to_csv(paths["manifests"] / "cases.csv", index=False)
    report = {"result_sha256": "x", "qc_passed": False, "max_y_plus": 1.0,
              "reference_coefficients": {"cl": 0.1, "cd": 0.01, "cm": 0.0},
              "integration_abs_error": {"cl": 0.0, "cd": 0.0}}
    monkeypatch.setattr(extract, "extract_case", lambda *_args, **_kwargs: report)
    extract.extract_cases(cfg, include_failed_qc=True)
    assert pd.read_csv(paths["manifests"] / "cases.csv").status.tolist() == ["planned", "extracted_failed_qc"]
