#!/usr/bin/env python3
"""Compare CFD coefficients with attributed experimental polars, without extrapolation."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def parse_uiuc_drag(path: str | Path, *, airfoil: str = "E387") -> pd.DataFrame:
    """Convert the UIUC Vol4 alpha/Cl/Cd drag-run table, preserving measured rows.

    Lift-run hysteresis branches are intentionally not merged into this table.
    Original files, attribution, GPL and the UIUC manifesto must accompany derived data.
    """
    path = Path(path)
    lines = path.read_text(encoding="utf-8").splitlines()
    comment = next((line.split(":", 1)[1].strip() for line in lines
                    if line.startswith("Comment:")), None)
    if not comment:
        raise ValueError("Missing experimental surface-condition comment")
    condition_key = re.sub(r"[^a-z0-9]+", "_", comment.lower()).strip("_")
    rows: list[dict[str, Any]] = []
    blocks = 0
    for i, line in enumerate(lines):
        if line.strip() != "Average Reynolds #:":
            continue
        blocks += 1
        reynolds = float(lines[i + 1].strip())
        if lines[i + 2].strip() != "Number of angles of attack:":
            raise ValueError("Unrecognized UIUC drag block header")
        count = int(lines[i + 3])
        if "alpha" not in lines[i + 4] or "Cd" not in lines[i + 4]:
            raise ValueError("Expected alpha/Cl/Cd columns in UIUC drag data")
        footer = lines[i + 5 + count]
        match = re.search(r"file\s+(\S+)\s+& reduced using program\s+(\S+)", footer)
        if match is None:
            raise ValueError("Expected data-run and reduction-version footer")
        for offset, numeric_line in enumerate(lines[i + 5:i + 5 + count]):
            numbers = [float(value) for value in numeric_line.split()]
            if len(numbers) != 11 or not np.all(np.isfinite(numbers)):
                raise ValueError("Expected three coefficients and eight spanwise drag measurements")
            row = {"airfoil": airfoil,
                   "reference_series": f"uiuc_vol4_{condition_key}_drag_runs",
                   "experiment_model": lines[0].split(":", 1)[1].strip(),
                   "surface_condition": comment, "reynolds": reynolds,
                   "alpha_deg": numbers[0], "cl": numbers[1], "cd": numbers[2],
                   "source_file": path.name, "source_line": i + 6 + offset,
                   "source_run": match.group(1), "reduction_version": match.group(2)}
            row.update({f"cd_span_{j + 1}": value for j, value in enumerate(numbers[3:])})
            rows.append(row)
    if not rows:
        raise ValueError("No UIUC drag data blocks found")
    expected = next((int(lines[i + 1]) for i, line in enumerate(lines)
                     if line.strip() == "Number of Reynolds #'s:"), None)
    if expected != blocks:
        raise ValueError(f"Declared {expected} Reynolds blocks but parsed {blocks}")
    return pd.DataFrame(rows)


def _passed(value: Any) -> bool:
    return str(value).strip().lower() in {"true", "1", "1.0"}


def compare_frames(
    reference: pd.DataFrame,
    cfd: pd.DataFrame,
    *,
    airfoil_id: str,
    reference_airfoil: str,
    cl_atol: float,
    cd_atol: float,
    re_relative_tolerance: float,
    include_failed_qc: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    tolerances = np.asarray([cl_atol, cd_atol, re_relative_tolerance], dtype=float)
    if np.any(~np.isfinite(tolerances)) or np.any(tolerances < 0):
        raise ValueError("All comparison tolerances must be explicit, finite and nonnegative")
    required_reference = {"airfoil", "reynolds", "alpha_deg", "cl", "cd"}
    required_cfd = {"case_id", "airfoil_id", "reynolds", "alpha_deg", "cl", "cd"}
    if not required_reference.issubset(reference.columns) or not required_cfd.issubset(cfd.columns):
        raise ValueError(f"Required reference columns: {sorted(required_reference)}; "
                         f"CFD columns: {sorted(required_cfd)}")
    ref = reference.loc[reference.airfoil == reference_airfoil].copy()
    selected = cfd.loc[cfd.airfoil_id == airfoil_id].copy()
    if ref.empty or selected.empty:
        raise ValueError("Requested reference airfoil or CFD airfoil ID has no rows")
    if "reference_series" in ref and ref.reference_series.nunique() > 1:
        raise ValueError("Reference CSV must contain one experimental series for the selected airfoil")
    if ref.duplicated(["reynolds", "alpha_deg"]).any():
        raise ValueError("Duplicate reference angles within a Reynolds block; select one sweep/branch")
    if not np.all(np.isfinite(ref[["reynolds", "alpha_deg", "cl", "cd"]])):
        raise ValueError("Reference coefficients and conditions must be finite")
    if (ref.reynolds <= 0).any():
        raise ValueError("Reference Reynolds numbers must be positive")
    reynolds_blocks = np.sort(ref.reynolds.unique())
    rows = []
    for _, case in selected.iterrows():
        row: dict[str, Any] = {
            "case_id": case.case_id, "airfoil_id": airfoil_id,
            "reference_airfoil": reference_airfoil, "reynolds": case.reynolds,
            "alpha_deg": case.alpha_deg, "cl_cfd": case.cl, "cd_cfd": case.cd,
            "cfd_qc_passed": _passed(case.get("qc_passed", False)), "comparison_status": "skipped",
        }
        rows.append(row)
        if not row["cfd_qc_passed"] and not include_failed_qc:
            row["reason"] = "cfd_qc_not_passed"
            continue
        if not np.all(np.isfinite([case.reynolds, case.alpha_deg, case.cl, case.cd])):
            row["reason"] = "nonfinite_cfd_conditions_or_coefficients"
            continue
        relative_errors = np.abs(reynolds_blocks - case.reynolds) / reynolds_blocks
        match_index = int(np.argmin(relative_errors))
        matched_re = float(reynolds_blocks[match_index])
        row["reference_reynolds"] = matched_re
        row["reynolds_relative_mismatch"] = float(relative_errors[match_index])
        if relative_errors[match_index] > re_relative_tolerance:
            row["reason"] = "no_reynolds_block_within_tolerance"
            continue
        polar = ref.loc[ref.reynolds == matched_re].sort_values("alpha_deg")
        if case.alpha_deg < polar.alpha_deg.min() or case.alpha_deg > polar.alpha_deg.max():
            row["reason"] = "alpha_outside_reference_range"
            continue
        for coefficient, tolerance in (("cl", cl_atol), ("cd", cd_atol)):
            reference_value = float(np.interp(case.alpha_deg, polar.alpha_deg, polar[coefficient]))
            error = float(case[coefficient] - reference_value)
            row[f"{coefficient}_reference"] = reference_value
            row[f"{coefficient}_signed_error"] = error
            row[f"{coefficient}_absolute_error"] = abs(error)
            row[f"{coefficient}_relative_error"] = (
                abs(error) / abs(reference_value) if abs(reference_value) > 1e-12 else np.nan
            )
            row[f"{coefficient}_within_tolerance"] = abs(error) <= tolerance
        row["within_tolerances"] = row["cl_within_tolerance"] and row["cd_within_tolerance"]
        row["comparison_status"] = "compared"
        row["reason"] = ""
    results = pd.DataFrame(rows)
    compared = results.loc[results.comparison_status == "compared"]
    summary = {
        "cfd_airfoil_id": airfoil_id, "reference_airfoil": reference_airfoil,
        "selected_cases": len(selected), "compared_cases": len(compared),
        "skipped_cases": len(results) - len(compared),
        "tolerances": {"cl_absolute": cl_atol, "cd_absolute": cd_atol,
                       "reynolds_relative": re_relative_tolerance},
        "matching": "nearest_Re_block_within_tolerance; linear_alpha_interpolation_inside_range_only",
        "reynolds_interpolation": False,
        "include_failed_qc": include_failed_qc,
        "candidate_agreement_gate_passed": bool(len(compared) == len(selected)
            and len(compared) > 0 and compared.within_tolerances.all()
            and compared.cfd_qc_passed.all()),
        "physical_validation_complete": False,
        "limitations": [
            "A tolerance pass only reports coefficient agreement at these conditions.",
            ("Geometry identity, tunnel/model differences, transition/turbulence sensitivity, "
             "experimental uncertainty and mesh independence require separate assessment."),
            "No interpolation across Reynolds numbers, sweep branches or experimental series.",
        ],
    }
    if not compared.empty:
        summary["errors"] = {
            key: {"mae": float(compared[f"{key}_absolute_error"].mean()),
                  "rmse": float(np.sqrt(np.mean(compared[f"{key}_signed_error"] ** 2))),
                  "max_absolute": float(compared[f"{key}_absolute_error"].max())}
            for key in ("cl", "cd")
        }
    return results, summary


def write_plot(reference: pd.DataFrame, results: pd.DataFrame, output: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    compared = results.loc[results.comparison_status == "compared"]
    figure, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for ax, coefficient in zip(axes, ("cl", "cd")):
        for reynolds, polar in reference.groupby("reynolds"):
            polar = polar.sort_values("alpha_deg")
            line, = ax.plot(polar.alpha_deg, polar[coefficient], lw=1, alpha=0.7,
                            label=f"Experiment Re={reynolds:g}")
            if not compared.empty:
                points = compared.loc[compared.reference_reynolds == reynolds]
                ax.scatter(points.alpha_deg, points[f"{coefficient}_cfd"], marker="x",
                           color=line.get_color(), s=55)
        ax.set(xlabel="Angle of attack (deg)", ylabel=coefficient.upper())
        ax.grid(alpha=0.2)
    axes[0].legend(fontsize=7)
    source_label = ("UIUC Low-Speed Airfoil Test program reference"
                    if "reference_series" in reference and
                    reference.reference_series.astype(str).str.startswith("uiuc_").all()
                    else "Experimental reference")
    figure.suptitle(f"{source_label}; crosses: CFD\n"
                   "Coefficient comparison only; full physical validation remains separate", fontsize=10)
    figure.savefig(output, dpi=180)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    convert = commands.add_parser("convert-uiuc", help="Convert original Vol4 drag-run numeric file")
    convert.add_argument("--source", required=True)
    convert.add_argument("--output", required=True)
    convert.add_argument("--airfoil", default="E387")
    compare = commands.add_parser("compare", help="Write comparison.csv and comparison.json")
    compare.add_argument("--reference-csv", required=True)
    compare.add_argument("--cfd-manifest", required=True)
    compare.add_argument("--airfoil-id", required=True, help="Explicit CFD geometry ID to compare")
    compare.add_argument("--reference-airfoil", required=True)
    compare.add_argument("--cl-atol", type=float, required=True)
    compare.add_argument("--cd-atol", type=float, required=True)
    compare.add_argument("--re-relative-tolerance", type=float, required=True)
    compare.add_argument("--output-dir", required=True)
    compare.add_argument("--include-failed-qc", action="store_true", help="Diagnostic comparisons only")
    compare.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    if args.command == "convert-uiuc":
        destination = Path(args.output)
        if destination.exists():
            raise FileExistsError(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        parse_uiuc_drag(args.source, airfoil=args.airfoil).to_csv(destination, index=False)
        print(destination)
        return
    reference = pd.read_csv(args.reference_csv)
    results, summary = compare_frames(
        reference, pd.read_csv(args.cfd_manifest), airfoil_id=args.airfoil_id,
        reference_airfoil=args.reference_airfoil, cl_atol=args.cl_atol, cd_atol=args.cd_atol,
        re_relative_tolerance=args.re_relative_tolerance, include_failed_qc=args.include_failed_qc,
    )
    summary["inputs"] = {
        key: {"path": str(Path(path).resolve()), "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest()}
        for key, path in (("reference_csv", args.reference_csv), ("cfd_manifest", args.cfd_manifest))
    }
    output = Path(args.output_dir)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Use an empty comparison output directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    results.to_csv(output / "comparison.csv", index=False)
    (output / "comparison.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if args.plot:
        write_plot(reference.loc[reference.airfoil == args.reference_airfoil], results, output / "comparison.png")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
