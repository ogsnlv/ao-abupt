"""Optional external baseline. Run in the separate environment listed in the README."""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from ao_abupt.airfoil import read_dat
from ao_abupt.config import load_config
from ao_abupt.dataset import DATASET_VERSION, read_index, validate_index, verify_file
from ao_abupt.geometry_catalog import geometry_digest, screen_airfoil, sha256_file
from ao_abupt.validation import REFERENCE_DIRECTORY, _reference_inputs

from .evaluation import coefficient_errors
from .mission import InfeasibleDesign, Mission, evaluate_mission

MODEL = "xxxlarge"
NCRIT = (9., 8., 10.)


def predict(vector, alpha_deg, reynolds, ncrit):
    import neuralfoil

    if vector.shape != (18,) or vector[-1] != 0 or not np.isfinite(vector).all():
        raise ValueError("NeuralFoil control requires the 18-parameter sharp-TE CST vector")
    parameters = {"upper_weights": vector[:8], "lower_weights": vector[8:16],
                  "leading_edge_weight": vector[16], "TE_thickness": vector[17]}
    output = neuralfoil.get_aero_from_kulfan_parameters(parameters, alpha=alpha_deg, Re=reynolds,
                                                         n_crit=ncrit, model_size=MODEL)
    values = np.column_stack([output[key] for key in ("CL", "CD", "CM", "analysis_confidence")])
    if not np.isfinite(values).all():
        raise InfeasibleDesign("NeuralFoil returned nonfinite predictions")
    return values


def mission_results(vector, mission):
    """Ncrit is its own sensitivity parameter. There is no assumed Tu conversion."""
    points = tuple(p for p in mission.points if p.turbulence_intensity == mission.nominal_tu)
    limited = replace(mission, points=points, objective="nominal")
    cases = []
    for ncrit in NCRIT:
        def evaluate(raw, ncrit=ncrit):
            return predict(vector, np.rad2deg(np.arctan2(raw[:, 2], raw[:, 3])), 10 ** raw[:, 0], ncrit)[:, :3]

        try:
            report = evaluate_mission(limited, evaluate)
            for row in report["states"]:
                row.pop("turbulence_intensity")
                row["analysis_confidence"] = float(predict(
                    vector, row["alpha_deg"], row["reynolds"], ncrit)[0, 3])
            cases.append({"ncrit": ncrit, "feasible": True, "states": report["states"],
                          "energy_j_per_m": report["energy_j_per_m"]})
        except InfeasibleDesign as error:
            cases.append({"ncrit": ncrit, "feasible": False, "reason": str(error)})
    return cases


def reference_results(workflow: dict, mission: Mission) -> dict:
    reference, _ = _reference_inputs(REFERENCE_DIRECTORY)
    path = REFERENCE_DIRECTORY / "e387.dat"
    name, sections = read_dat(path)
    airfoil = screen_airfoil(name, sections, str(path), workflow["airfoils"])
    vector = airfoil.cst.vector()
    rows = []
    for ncrit in NCRIT:
        for key, state in reference.items():
            cl, cd, cm, confidence = predict(vector, state["alpha_deg"], state["reynolds"], ncrit)[0]
            rows.append({"name": key, "ncrit": ncrit, "reynolds": state["reynolds"],
                         "alpha_deg": state["alpha_deg"], "cl": float(cl), "cd": float(cd),
                         "cm": float(cm), "analysis_confidence": float(confidence),
                         "measured_cl": state["cl"], "measured_cd": state["cd"],
                         "abs_error_cl": abs(float(cl) - state["cl"]),
                         "abs_error_cd": abs(float(cd) - state["cd"])})
    return {"reference_points": rows, "mission_sensitivity": mission_results(vector, mission),
            "geometry_sha256": geometry_digest(airfoil.contour), "cst_vector": vector.tolist(),
            "reference_sha256": sha256_file(REFERENCE_DIRECTORY / "e387_clean.csv")}


def compare_dataset(root: Path, split: str, output: Path) -> dict:
    schema = json.loads((root / "schema.json").read_text())
    geometry = schema["geometry"]
    if (schema.get("version") != DATASET_VERSION or geometry["cst_weights_per_side"] != 8
            or geometry["cst_n1"] != .5 or geometry["cst_n2"] != 1.):
        raise ValueError("Unsupported dataset schema or CST basis")
    frame = read_index(root / "index.csv")
    validate_index(frame, all_splits=True)
    subset = frame[frame.split == split]
    records = []
    for _, rows in subset.groupby("airfoil_id"):
        for row in rows.to_dict("records"):
            verify_file(root / row["result_path"], row, schema)
        with np.load(root / rows.iloc[0].result_path) as sample:
            vector = sample["cst_vector"].astype(float)
        for ncrit in NCRIT:
            predictions = predict(vector, rows.alpha_deg.to_numpy(), rows.reynolds.to_numpy(), ncrit)
            for row, (cl, cd, cm, confidence) in zip(rows.to_dict("records"), predictions, strict=True):
                records.append({**row, "pred_cl": cl, "pred_cd": cd, "pred_cm": cm,
                                "analysis_confidence": confidence, "ncrit": ncrit})
    compared = pd.DataFrame(records)
    compared.to_csv(output.with_suffix(".predictions.csv"), index=False)
    return {"split": split, "index_sha256": sha256_file(root / "index.csv"),
            "errors_by_ncrit": {str(n): coefficient_errors(compared[compared.ncrit == n], schema["sampling"])
                                for n in NCRIT}}


def main():
    import aerosandbox
    import neuralfoil

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/workflow.uav.yaml")
    parser.add_argument("--mission", default="config/mission.uav.yaml")
    parser.add_argument("--dataset-dir", type=Path)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--design", type=Path, help="Evaluate an optimizer result JSON at target lift")
    args = parser.parse_args()
    workflow = load_config(args.config)
    settings = yaml.safe_load(Path(args.mission).read_text())
    mission = Mission.from_config(settings, workflow["sampling"], workflow["airfoils"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    result = reference_results(workflow, mission)
    if args.design:
        report = json.loads(args.design.read_text())
        if report["sampling"] != {k: workflow["sampling"][k] for k in report["sampling"]}:
            raise ValueError("Design and baseline solver conditions differ")
        if report["mission"] != dict(settings, objective=report["mission"]["objective"]):
            raise ValueError("Design and baseline mission settings differ")
        result["design_sha256"] = sha256_file(args.design)
        result["design_sensitivity"] = mission_results(np.array(report["best"]["cst_vector"]), mission)
    if args.dataset_dir:
        result["held_out"] = compare_dataset(args.dataset_dir, args.split, args.output)
    result.update(neuralfoil=neuralfoil.__version__, aerosandbox=aerosandbox.__version__, model=MODEL,
                  primary_ncrit=NCRIT[0], mission=settings, elapsed_seconds=time.monotonic() - started,
                  limitation="External XFOIL-trained comparison. Ncrit sensitivity has no calibrated RANS Tu mapping.")
    args.output.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
