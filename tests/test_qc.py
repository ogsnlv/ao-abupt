import json
from pathlib import Path

import pytest

from ao_abupt.qc import evaluate_case, parse_force_coefficients, parse_yplus


def _cfg():
    return {"solver": {"family": "incompressible_steady_rans", "residual_control": {"p": 1e-6, "U": 2e-6}, "convergence": {
        "force_window": 30, "max_relative_std_cl": 0.002,
        "max_relative_std_cd": 0.01, "require_residual_control": True,
    }}}


def _valid_case(tmp_path: Path):
    case = tmp_path / "airfoil_case"
    force_dir = case / "postProcessing" / "forceCoeffs" / "0"
    force_dir.mkdir(parents=True)
    rows = ["# Time Cd Cs Cl CmRoll CmPitch CmYaw"]
    rows.extend(f"{i} 0.02 0 0.5 0 -0.02 0" for i in range(1, 41))
    (force_dir / "coefficient.dat").write_text("\n".join(rows))
    (case / "log.simpleFoam").write_text(
        "trapFpe: Floating point exception trapping enabled (FOAM_SIGFPE).\n"
        "Time = 40\nSolving for p, Initial residual = 1e-8, Final residual = 1e-9\n"
        "Solving for Ux, Initial residual = 1e-8, Final residual = 1e-9\n"
        "Solving for Uz, Initial residual = 1e-8, Final residual = 1e-9\n"
        "SIMPLE solution converged in 40 iterations\nEnd\n"
    )
    vtk = case / "VTK"
    (vtk / "aerofoil").mkdir(parents=True)
    header = "# vtk DataFile Version 2.0\nexample\nASCII\nDATASET POLYDATA\nFIELD FieldData 1\nTimeValue 1 1 float\n40\n"
    (vtk / "case_40.vtk").write_text(header)
    (vtk / "aerofoil" / "aerofoil_40.vtk").write_text(header)
    yp = case / "postProcessing" / "yPlus" / "0"
    yp.mkdir(parents=True)
    (yp / "yPlus.dat").write_text("# Time patch min max average\n40 aerofoil 0.02 0.75 0.337\n")
    (case / "mesh_parameters.json").write_text(json.dumps({"check_mesh_accepted": True}))
    return case


def test_force_parser_and_qc(tmp_path: Path):
    case = _valid_case(tmp_path)
    assert parse_force_coefficients(case)["Cd"][-1] == 0.02
    report = evaluate_case(case, _cfg())
    assert report["passed"], report["reasons"]
    assert not report["floating_point_exception"]


@pytest.mark.parametrize("replace,with_text,reason", [
    ("solution converged", "solution not converged", "residual_control_not_reached"),
    ("solution converged", "solution unconverged", "residual_control_not_reached"),
    ("SIMPLE solution", "End\nSIMPLE solution", "residual_control_not_reached"),
    ("for Ux,", "for U,", "residual_above_limit_U"),
    ("for Uz,", "for Uy,", "residual_above_limit_U"),
    ("for Uz, Initial residual = 1", "for Uz, Initial residual = -1", "residual_above_limit_U"),
])
def test_qc_requires_positive_convergence_and_both_in_plane_residuals(tmp_path, replace, with_text, reason):
    case = _valid_case(tmp_path)
    log = case / "log.simpleFoam"
    content = log.read_text().replace(replace, with_text)
    if with_text.startswith("End"):
        content = content.removesuffix("End\n")
    log.write_text(content)
    report = evaluate_case(case, _cfg())
    assert not report["passed"]
    assert reason in report["reasons"]


def test_force_parser_v2512_header_fallback(tmp_path: Path):
    force_dir = tmp_path / "postProcessing" / "forceCoeffs" / "0"
    force_dir.mkdir(parents=True)
    (force_dir / "coefficient.dat").write_text(
        "0 0.020 0.001 0.019 -0.500 -0.010 -0.490 -0.025 0 0 0 0 0\n"
    )
    parsed = parse_force_coefficients(tmp_path)
    assert parsed["Cd"][-1] == 0.020
    assert parsed["Cl"][-1] == -0.500
    assert parsed["CmPitch"][-1] == -0.025


def test_parse_v2512_yplus(tmp_path: Path):
    output = tmp_path / "postProcessing" / "yPlus" / "0"
    output.mkdir(parents=True)
    (output / "yPlus.dat").write_text(
        "# Time patch min max average\n6000 aerofoil 0.025 0.750 0.337\n"
        "6000 inlet 0 0 0\n"
    )
    assert parse_yplus(tmp_path) == {"minimum": 0.025, "maximum": 0.75, "average": 0.337}


def test_archived_logs_cannot_certify_active_case(tmp_path: Path):
    case = _valid_case(tmp_path)
    (case / "log.simpleFoam").rename(case / "log.simpleFoam.baseline")
    report = evaluate_case(case, _cfg())
    assert not report["passed"]
    assert "missing_solver_log" in report["reasons"]


def test_unfinished_appended_restart_is_not_finished(tmp_path: Path):
    case = _valid_case(tmp_path)
    with (case / "log.simpleFoam").open("a") as f:
        f.write("Time = 41\nSolving for p, Initial residual = 0.1, Final residual = 0.01\n")
    report = evaluate_case(case, _cfg())
    assert "solver_not_finished" in report["reasons"]
    assert "vtk_solver_time_mismatch" in report["reasons"]
    assert "residual_above_limit_p" in report["reasons"]


@pytest.mark.parametrize("value", ["nan", "inf"])
def test_nonfinite_force_coefficients_fail(tmp_path: Path, value: str):
    case = _valid_case(tmp_path)
    with (case / "postProcessing/forceCoeffs/0/coefficient.dat").open("a") as f:
        f.write(f"\n41 {value} 0 0.5 0 -0.02 0\n")
    report = evaluate_case(case, _cfg())
    assert "missing_or_invalid_force_coefficients" in report["reasons"]


def test_field_yplus_and_force_times_must_agree(tmp_path: Path):
    case = _valid_case(tmp_path)
    (case / "postProcessing/yPlus/0/yPlus.dat").write_text("39 aerofoil 0.02 1.25 0.4\n")
    report = evaluate_case(case, _cfg())
    assert "y_plus_solver_time_mismatch" in report["reasons"]
    assert "y_plus_above_limit" in report["reasons"]


def test_mesh_evidence_is_required(tmp_path: Path):
    case = _valid_case(tmp_path)
    (case / "mesh_parameters.json").write_text('{"check_mesh_accepted": false}')
    report = evaluate_case(case, _cfg())
    assert "mesh_not_validated" in report["reasons"]


def test_force_histories_are_sorted_by_simulation_time(tmp_path: Path):
    case = _valid_case(tmp_path)
    restart = case / "postProcessing/forceCoeffs/35"
    restart.mkdir()
    (restart / "coefficient.dat").write_text("# Time Cd Cs Cl CmRoll CmPitch CmYaw\n40 0.03 0 0.6 0 0 0\n41 0.03 0 0.6 0 0 0\n")
    parsed = parse_force_coefficients(case)
    assert len(parsed["Time"]) == 41
    assert parsed["Cd"][-2:].tolist() == [0.03, 0.03]


def test_qc_rejects_case_metadata_with_other_units(tmp_path: Path):
    from ao_abupt.physics import solver_family_metadata
    case = _valid_case(tmp_path)
    cfg = _cfg()
    metadata = solver_family_metadata(cfg['solver']['family'])
    (case / 'case.json').write_text(json.dumps(metadata))
    report = evaluate_case(case, cfg)
    assert report['passed'], report['reasons']
    metadata['pressure_convention'] = 'absolute_Pa'
    (case / 'case.json').write_text(json.dumps(metadata))
    assert 'solver_family_or_units_mismatch' in evaluate_case(case, cfg)['reasons']


def test_old_convergence_marker_cannot_certify_completed_restart(tmp_path: Path):
    case = _valid_case(tmp_path)
    with (case / 'log.simpleFoam').open('a') as stream:
        stream.write('Time = 40\nSolving for p, Initial residual = 1e-8, Final residual = 1e-9\n'
                     'Solving for Ux, Initial residual = 1e-8, Final residual = 1e-9\n'
                     'Solving for Uz, Initial residual = 1e-8, Final residual = 1e-9\nEnd\n')
    report = evaluate_case(case, _cfg())
    assert 'residual_control_not_reached' in report['reasons']
