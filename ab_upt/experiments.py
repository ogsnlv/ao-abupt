"""Run fixed-split coefficient and field controls, then compare their CAD-based predictions."""
from __future__ import annotations

import argparse
import copy
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ao_abupt.dataset import COEFFICIENT_COLUMNS, read_index

from .coefficient_model import train_coefficients
from .design_space import InfeasibleDesign
from .evaluation import coefficient_errors
from .mission import Mission, solve_lift
from .optimization_example import load_predictors
from .training import _save_json_atomic, load_config, run_training
from .verification import read_verified_polars

METHODS = ("coefficient_mlp", "full", "no_volume_loss", "no_coefficient_loss")


def experiment_config(base: dict, root: Path, method: str, seed: int) -> dict:
    if method not in METHODS or seed < 0:
        raise ValueError("Unknown method or negative seed")
    config = copy.deepcopy(base)
    config["training"]["seed"] = seed
    config["output_dir"] = str(root / method / f"seed-{seed}")
    if method == "no_volume_loss":
        weights = config["loss"]["field_weights"]
        for key in weights:
            if key.startswith("volume_"):
                weights[key] = 0.
    elif method == "no_coefficient_loss":
        config["loss"]["coefficient_weight"] = 0.
    return config


def fit(config: dict, method: str) -> dict:
    """Use the same train/validation/test cases and epoch ceiling for every method."""
    output = Path(config["output_dir"])
    device = torch.device(config["training"]["device"])
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.monotonic()
    if method == "coefficient_mlp":
        result = train_coefficients(config)
        parameters = result["parameter_count"]
    else:
        last = output / "last.pt"
        result = run_training(config, resume=last if last.is_file() else None, evaluate_test=False)
        parameters = json.loads((output / "run_info.json").read_text())["parameters"]
    report = {"method": method, "seed": config["training"]["seed"], "device": str(device),
              "best_epoch": result["best_epoch"], "checkpoint": result["checkpoint"],
              "dataset_fingerprint": result["data_info"]["fingerprint"],
              "split_counts": result["data_info"]["split_counts"], "parameters": parameters,
              "invocation_seconds": time.monotonic() - started,
              "peak_gpu_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None}
    _save_json_atomic(output / "fit_summary.json", report)
    return report


@torch.no_grad()
def compare(checkpoints: list[str], dataset_dir: str | Path, output: Path, split: str, device: str) -> dict:
    """Predict at the verified conditions on each held-out shape, using the optimizer quadrature."""
    if split not in {"validation", "test"}:
        raise ValueError("Evaluation needs a held-out split")
    root = Path(dataset_dir)
    schema = json.loads((root / "schema.json").read_text())
    frame = read_index(root / "index.csv")
    target_device = torch.device(device)
    predict, support, _, provenance = load_predictors(checkpoints, root, target_device)
    if target_device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(target_device)
    predictions = []
    elapsed = 0.
    for row in frame[frame.split == split].to_dict("records"):
        with np.load(root / row["result_path"], allow_pickle=False) as sample:
            vector, raw = sample["cst_vector"], sample["condition"]
        design = torch.as_tensor(vector, dtype=torch.float32, device=target_device)
        conditions = torch.as_tensor(raw[None], dtype=torch.float32, device=target_device)
        if target_device.type == "cuda":
            torch.cuda.synchronize(target_device)
        start = time.monotonic()
        coefficients = predict(design, conditions)[:, 0].cpu().numpy()
        elapsed += time.monotonic() - start
        record = {**row, **support.assess(vector)}
        for i, key in enumerate(COEFFICIENT_COLUMNS):
            record[f"pred_{key}"] = float(coefficients[:, i].mean())
            if len(coefficients) > 1:
                record[f"std_{key}"] = float(coefficients[:, i].std(ddof=1))
        predictions.append(record)
    results = pd.DataFrame(predictions)
    report = coefficient_errors(results, schema.get("sampling"))
    report.update(model=provenance, split=split, device=device, inference_seconds=elapsed,
                  inference_ms_per_case=elapsed * 1000 / len(results),
                  peak_gpu_bytes=(torch.cuda.max_memory_allocated(target_device)
                                  if target_device.type == "cuda" else None),
                  measure="Mean over seeds at the same physical states. Field models use CST surface integration.")
    output.mkdir(parents=True, exist_ok=True)
    results.to_csv(output / f"{split}_predictions.csv", index=False)
    _save_json_atomic(output / f"{split}_comparison.json", report)
    return report


@torch.no_grad()
def compare_polars(checkpoints: list[str], dataset_dir: str | Path, output: Path,
                   audit: Path, device: str, workflow: Path = Path("config/workflow.uav.yaml")) -> dict:
    """Separate unresolved CFD, lift feasibility and drag errors at independently solved incidence."""
    plan, evidence = read_verified_polars(audit, workflow)
    root = Path(dataset_dir)
    schema = json.loads((root / "schema.json").read_text())
    frame = read_index(root / "index.csv")
    seen = frame.loc[frame.split != "test"]
    mission = Mission.from_config(plan["identity"]["mission"], schema["sampling"], schema["geometry"])
    points = [p for p in mission.points if p.turbulence_intensity == mission.nominal_tu]
    if [asdict(p) for p in points] != plan["identity"]["points"]:
        raise ValueError("Verification and prediction conditions differ")
    predict, support, _, model = load_predictors(checkpoints, dataset_dir, torch.device(device))
    records = []
    for shape, result in zip(plan["shapes"], evidence["shapes"], strict=True):
        if (shape["name"] != result["name"] or shape["split"] != "test"
                or shape["geometry_sha256"] in set(seen.geometry_sha256)
                or shape["group"] in set(seen.geometry_group)):
            raise ValueError("The polar must belong to an independent held-out geometry")
        design = torch.tensor(shape["vector"], dtype=torch.float32, device=device)

        def estimate(raw, design=design):
            return predict(design, design.new_tensor(raw)).cpu().numpy()

        grids = result["grid_results"]
        for point, fine, enlarged in zip(points, grids["refined"], grids["enlarged"], strict=True):
            if any(left.get(key) != value for left in (fine, enlarged) for key, value in asdict(point).items()):
                raise ValueError("Polar state differs from the prescribed condition")
            confirmed = (fine["feasible"] and enlarged["feasible"] and all(
                abs(fine["solution"][key] - enlarged["solution"][key]) <= limit
                for key, limit in plan["identity"]["domain_limits"].items()))
            record = {"geometry_group": shape["group"], "phase": point.phase, "target_cl": point.target_cl,
                      "cfd_confirmed": confirmed, "refined_status": fine["status"],
                      "domain_status": enlarged["status"], **support.assess(shape["vector"])}
            try:
                pred = solve_lift(point, mission, estimate)
                record.update(predicted_feasible=True, predicted_alpha_deg=pred["alpha_deg"],
                              predicted_cd=pred["cd"])
                if confirmed:
                    record.update(cfd_cd=fine["solution"]["cd"], cfd_alpha_deg=fine["solution"]["alpha_deg"],
                                  abs_cd_error=abs(fine["solution"]["cd"] - pred["cd"]),
                                  abs_alpha_error_deg=abs(fine["solution"]["alpha_deg"] - pred["alpha_deg"]))
            except InfeasibleDesign as error:
                record.update(predicted_feasible=False, reason=str(error))
            records.append(record)
    matched = [r for r in records if r["cfd_confirmed"] and r["predicted_feasible"]]
    confirmed_count = sum(r["cfd_confirmed"] for r in records)
    report = {"model": model, "verification_plan_sha256": evidence["verification_plan_sha256"],
              "gate_sha256": evidence["gate_sha256"], "states": len(records), "cfd_confirmed": confirmed_count,
              "cfd_unconfirmed": len(records) - confirmed_count, "jointly_feasible": len(matched),
              "missed_confirmed_states": confirmed_count - len(matched),
              "target_lift_cd_mae": (float(np.mean([r["abs_cd_error"] for r in matched])) if matched else None),
              "alpha_mae_deg": (float(np.mean([r["abs_alpha_error_deg"] for r in matched])) if matched else None),
              "details": records}
    output.mkdir(parents=True, exist_ok=True)
    _save_json_atomic(output / "polar_comparison.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fit", "score", "score-polars"))
    parser.add_argument("--config", default="config/training.uav.yaml")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--methods", choices=METHODS, nargs="+", required=True)
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--verification-dir", type=Path)
    parser.add_argument("--workflow", type=Path, default=Path("config/workflow.uav.yaml"),
                        help="Workflow used to generate the independent polars")
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--device", choices=("cpu", "cuda"))
    args = parser.parse_args()
    base = load_config(args.config)
    if args.device:
        base["training"]["device"] = args.device
    seeds = args.seeds or [base["training"]["seed"]]
    if len(set(seeds)) != len(seeds) or len(set(args.methods)) != len(args.methods):
        parser.error("Specify distinct seeds and methods")
    for method in args.methods:
        configs = [experiment_config(base, args.output, method, seed) for seed in seeds]
        if args.action == "fit":
            for config in configs:
                print(json.dumps(fit(config, method)), flush=True)
        else:
            paths = [str(Path(config["output_dir"]) / "best.pt") for config in configs]
            if args.action == "score-polars":
                if args.verification_dir is None:
                    parser.error("score-polars requires --verification-dir")
                report = compare_polars(paths, base["dataset_dir"], args.output / method,
                                        args.verification_dir, base["training"]["device"], args.workflow)
                print(json.dumps({"method": method, "states": report["states"],
                                  "jointly_feasible": report["jointly_feasible"],
                                  "target_lift_cd_mae": report["target_lift_cd_mae"]}), flush=True)
                continue
            report = compare(paths, base["dataset_dir"], args.output / method,
                             args.split, base["training"]["device"])
            print(json.dumps({"method": method, "cases": report["cases"],
                              "group_mean_mae": report["group_mean_mae"]}), flush=True)


if __name__ == "__main__":
    main()
