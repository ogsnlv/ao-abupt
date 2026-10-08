import hashlib
import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("compare_reference", ROOT / "scripts" / "compare_reference.py")
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)
REFERENCE_DIR = ROOT / "data" / "reference" / "uiuc_e387_vol4"


def reference_fixture():
    return pd.DataFrame({"airfoil": ["fixture"] * 3, "reynolds": [300000.0] * 3,
                         "alpha_deg": [0.0, 2.0, 4.0], "cl": [0.2, 0.4, 0.6],
                         "cd": [0.01, 0.012, 0.016]})


def cfd_fixture():
    return pd.DataFrame({"case_id": ["a"], "airfoil_id": ["shape-a"],
                         "reynolds": [300000.0], "alpha_deg": [1.0],
                         "cl": [0.31], "cd": [0.0111], "qc_passed": [True]})


def compare(cfd, reference=None, **kwargs):
    return MODULE.compare_frames(reference_fixture() if reference is None else reference,
                                 cfd, airfoil_id="shape-a", reference_airfoil="fixture",
                                 cl_atol=0.02, cd_atol=0.0002,
                                 re_relative_tolerance=0.001, **kwargs)


def test_uiuc_conversion_keeps_exact_rows_runs_and_source_lines():
    parsed = MODULE.parse_uiuc_drag(REFERENCE_DIR / "e387_c_drg.txt")
    saved = pd.read_csv(REFERENCE_DIR / "e387_clean.csv")
    pd.testing.assert_frame_equal(parsed, saved)
    assert len(parsed) == 112
    assert sorted(parsed.reynolds.unique()) == [100029, 199879, 300289, 349865, 459961, 500094]
    row = parsed.loc[(parsed.reynolds == 300289) & (parsed.alpha_deg == 4.0)].iloc[0]
    assert row.cl == 0.817
    assert row.cd == 0.0105
    source_line = (REFERENCE_DIR / row.source_file).read_text().splitlines()[row.source_line - 1]
    assert [float(value) for value in source_line.split()[:3]] == [row.alpha_deg, row.cl, row.cd]


def test_download_hashes_and_required_attribution_are_intact():
    report = json.loads((REFERENCE_DIR / "download_provenance.json").read_text())
    for row in report["files"]:
        assert hashlib.sha256((REFERENCE_DIR / row["file"]).read_bytes()).hexdigest() == row["sha256"]
    for name in ["GPL.TXT", "MANIFEST.html", "COPYRIGHT_AND_TERMS.html", "ATTRIBUTION.txt"]:
        assert (REFERENCE_DIR / name).is_file()


def test_interpolation_inside_range_and_explicit_errors():
    results, summary = compare(cfd_fixture())
    assert results.iloc[0].cl_reference == pytest.approx(0.3)
    assert results.iloc[0].cd_reference == pytest.approx(0.011)
    assert summary["candidate_agreement_gate_passed"]
    assert not summary["physical_validation_complete"]


@pytest.mark.parametrize(("column", "value", "reason"), [
    ("alpha_deg", 5.0, "alpha_outside_reference_range"),
    ("reynolds", 500000, "no_reynolds_block_within_tolerance"),
    ("qc_passed", False, "cfd_qc_not_passed"),
])
def test_outside_range_and_failed_qc_are_not_silently_compared(column, value, reason):
    frame = cfd_fixture()
    frame.loc[0, column] = value
    results, summary = compare(frame)
    assert results.iloc[0].reason == reason
    assert summary["compared_cases"] == 0
    assert not summary["candidate_agreement_gate_passed"]


def test_diagnostic_failed_qc_never_passes_gate():
    frame = cfd_fixture()
    frame.loc[0, "qc_passed"] = False
    results, summary = compare(frame, include_failed_qc=True)
    assert results.iloc[0].comparison_status == "compared"
    assert not summary["candidate_agreement_gate_passed"]


def test_duplicate_angles_do_not_merge_hysteresis_branches():
    reference = reference_fixture()
    reference = pd.concat([reference, reference.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="select one sweep/branch"):
        compare(cfd_fixture(), reference)
