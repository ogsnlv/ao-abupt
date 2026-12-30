"""Gradient-based CST optimization over an operating envelope using trained AB-UPT."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
import yaml

from ao_abupt.dataset import read_index
from ao_abupt.geometry_catalog import sha256_file

from .coefficient_model import coefficient_predictor
from .cst_torch import DifferentiableCSTAirfoil
from .dataset_adapter import (
    fidelity_from_schema,
    integrate_pitching_moment,
    integrate_surface_coefficients,
)
from .design_space import InfeasibleDesign, ShapeSupport, check_geometry
from .mission import Mission
from .model_2d_conditioned import AnchoredBranchedUPT
from .optimization import optimize_mission
from .training import (
    CHECKPOINT_FORMAT_VERSION,
    FLOW_CONVENTION,
    _save_json_atomic,
    signature_digest,
    validate_dataset,
)
from .training import (
    load_config as load_training_config,
)


def checkpoint_sampling(state: dict) -> dict:
    """Require the explicit coordinate/field/context contract used during fitting."""
    if state.get("flow_convention") != FLOW_CONVENTION:
        raise ValueError("A checkpoint trained with the current flow convention is required")
    fidelity_from_schema(state.get("fidelity", {}))
    if state.get("data_info", {}).get("fidelity") != state["fidelity"]:
        raise ValueError("Checkpoint fidelity disagrees with its training dataset")
    model = state["model_config"]
    expected = {"ndim": 2, "input_dim": 2, "output_dim_surface": 3,
                "output_dim_volume": 4, "condition_dim": 5}
    if any(model.get(key) != value for key, value in expected.items()):
        raise ValueError("Optimization requires explicit 2D Cp/body-traction/velocity/vorticity model dimensions")
    if state["signature"]["model"] != model:
        raise ValueError("Checkpoint model and training signature disagree")
    sampling = dict(state["signature"]["sampling"])
    required = {"geometry_supernodes", "surface_anchors", "surface_queries", "volume_anchors",
                "volume_queries", "volume_box", "coordinate_scale"}
    if required - sampling.keys():
        raise ValueError(f"Checkpoint lacks explicit sampling settings: {sorted(required - sampling.keys())}")
    if sampling["coordinate_scale"] != 1.0 or sampling["surface_queries"] is not None:
        raise ValueError("Optimization requires coordinate_scale=1.0 and full-surface training queries")
    for name in ("geometry_supernodes", "surface_anchors", "volume_anchors", "volume_queries"):
        value = sampling[name]
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"Checkpoint {name} must be a positive integer")
    box = np.asarray(sampling["volume_box"], dtype=float)
    if (box.shape != (4,) or not np.isfinite(box).all() or
            not (box[0] < box[1] and box[2] < box[3] and box[1] > .75
                 and max(-2., box[2]) < min(2., box[3]))):
        raise ValueError("Checkpoint volume_box is incompatible with the trained anchor sampler")
    seed = state["signature"]["training"].get("seed")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("Checkpoint must record a nonnegative integer training seed")
    for name, width in (("condition", 5), ("surface_cp", 1), ("surface_ctau", 2), ("cst_vector", 18)):
        moments = state["normalization"][name]
        mean, std = np.asarray(moments["mean"]), np.asarray(moments["std"])
        if mean.shape != (width,) or std.shape != (width,) or not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std <= 0):
            raise ValueError(f"Invalid checkpoint normalization for {name}")
    return sampling


def normalize_condition(raw: torch.Tensor, normalization: dict) -> torch.Tensor:
    info = normalization["condition"]
    mean = torch.as_tensor(info["mean"], dtype=raw.dtype, device=raw.device)
    std = torch.as_tensor(info["std"], dtype=raw.dtype, device=raw.device)
    return (raw - mean) / std


def denormalize_field(value: torch.Tensor, name: str, normalization: dict) -> torch.Tensor:
    info = normalization[name]
    mean = torch.as_tensor(info["mean"], dtype=value.dtype, device=value.device)
    std = torch.as_tensor(info["std"], dtype=value.dtype, device=value.device)
    return value * std + mean


def fixed_volume_anchors(
    device: torch.device,
    n: int,
    volume_box,
    rng: np.random.Generator,
) -> torch.Tensor:
    # Match ABUPTAirfoilDataset._volume_anchor_points, including configurable box
    # clipping. Fixed samples across design steps keep the objective deterministic.
    xmin, xmax, zmin, zmax = map(float, volume_box)
    n_near = int(.5 * n)
    n_wake = int(.3 * n)
    n_global = n - n_near - n_wake
    near = np.column_stack([rng.uniform(-.5, 1.5, n_near), rng.uniform(-.75, .75, n_near)])
    wake = np.column_stack([rng.uniform(.75, min(10., xmax), n_wake),
                            rng.uniform(max(-2., zmin), min(2., zmax), n_wake)])
    global_points = np.column_stack([rng.uniform(xmin, xmax, n_global), rng.uniform(zmin, zmax, n_global)])
    return torch.from_numpy(np.concatenate([near, wake, global_points]).astype(np.float32)).to(device)


def evaluate_envelope(
    model: AnchoredBranchedUPT,
    cst_layer: DifferentiableCSTAirfoil,
    cst_vector: torch.Tensor,
    raw_conditions: torch.Tensor,
    normalization: dict,
    volume_anchors: torch.Tensor,
    volume_query: torch.Tensor,
    sampling: dict,
    *, include_moment: bool = False,
) -> torch.Tensor:
    """Return differentiable Cl and Cd, optionally followed by quarter-chord Cm."""
    geometry = cst_layer(cst_vector)
    surface_query, normals, ds = cst_layer.surface_segments(cst_vector)
    anchor_index = torch.as_tensor(np.linspace(0, len(surface_query) - 1,
        min(sampling["surface_anchors"], len(surface_query)), dtype=np.int64), device=geometry.device)
    surface_anchor = surface_query[anchor_index]
    geometry_supernode_idx = torch.as_tensor(np.linspace(0, len(geometry) - 1,
        min(sampling["geometry_supernodes"], len(geometry)), dtype=np.int64), device=geometry.device)
    # Query-only tokens never feed back to anchors or other queries in the
    # original AB-UPT attention blocks. Volume outputs are unused here; their
    # fixed query count follows the saved training sampling configuration.

    coefficients = []
    for raw_condition in raw_conditions:
        condition = normalize_condition(raw_condition, normalization).unsqueeze(0)
        prediction = model(
            geometry_position=geometry,
            geometry_supernode_idx=geometry_supernode_idx,
            geometry_batch_idx=None,
            flow_condition=condition,
            surface_anchor_position=surface_anchor.unsqueeze(0),
            volume_anchor_position=volume_anchors.unsqueeze(0),
            surface_query_position=surface_query.unsqueeze(0),
            volume_query_position=volume_query.unsqueeze(0),
        )
        cp = denormalize_field(
            prediction["surface_query_pressure"], "surface_cp", normalization
        )
        ctau = denormalize_field(
            prediction["surface_query_wallshearstress"], "surface_ctau", normalization
        )
        force_coefficients = integrate_surface_coefficients(cp, ctau, normals, ds, raw_condition)
        if include_moment:
            moment = integrate_pitching_moment(cp, ctau, normals, ds, surface_query)
            force_coefficients = torch.cat([force_coefficients, moment[None]])
        coefficients.append(force_coefficients)
    return torch.stack(coefficients)


def optimize_cst(
    model: AnchoredBranchedUPT,
    initial_cst: torch.Tensor,
    raw_conditions: torch.Tensor,
    normalization: dict,
    sampling: dict,
    seed: int,
    cst_layer: DifferentiableCSTAirfoil,
    steps: int = 200,
    learning_rate: float = 2e-3,
    robustness_weight: float = 0.25,
) -> tuple[torch.Tensor, list[float]]:
    """Legacy fixed-angle L/D comparison, separate from the default target-lift mission."""
    device = initial_cst.device
    cst_layer = cst_layer.to(device)
    rng = np.random.default_rng(seed)
    volume_anchors = fixed_volume_anchors(device, sampling["volume_anchors"], sampling["volume_box"], rng)
    volume_query = fixed_volume_anchors(device, sampling["volume_queries"], sampling["volume_box"], rng)
    design = torch.nn.Parameter(initial_cst.clone())
    optimizer = torch.optim.Adam([design], lr=learning_rate)

    bounds = normalization["cst_vector"]
    lower_bound = torch.as_tensor(bounds["min"], device=device)
    upper_bound = torch.as_tensor(bounds["max"], device=device)
    if (lower_bound.shape != design.shape or upper_bound.shape != design.shape or
            not torch.isfinite(lower_bound).all() or not torch.isfinite(upper_bound).all() or
            torch.any(lower_bound > upper_bound) or torch.any(design < lower_bound) or torch.any(design > upper_bound)):
        raise ValueError("Initial CST design and finite bounds must match the training parameter range")
    if steps < 0 or learning_rate <= 0 or not np.isfinite([learning_rate, robustness_weight]).all():
        raise ValueError("Invalid fixed-condition optimization settings")
    if len(raw_conditions) == 0 or robustness_weight < 0:
        raise ValueError("At least one condition and a nonnegative robustness weight are required")
    check_geometry(design.detach().cpu().numpy(), bounds=bounds)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    def score():
        coefficients = evaluate_envelope(
            model, cst_layer, design, raw_conditions, normalization, volume_anchors, volume_query, sampling
        )
        if not torch.isfinite(coefficients).all() or torch.any(coefficients[:, 1] <= 0):
            raise InfeasibleDesign("Invalid coefficients in fixed-condition comparison")
        ratio = coefficients[:, 0] / coefficients[:, 1]
        return ratio.mean() - robustness_weight * ratio.std(unbiased=False)

    best = float(score().detach())
    best_design = design.detach().clone()
    history: list[float] = []
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        (-score()).backward()
        optimizer.step()
        with torch.no_grad():
            design.clamp_(lower_bound, upper_bound)
            design[-1] = 0.
            try:
                check_geometry(design.detach().cpu().numpy(), bounds=bounds)
                candidate = float(score())
            except InfeasibleDesign:
                candidate = -math.inf
            if candidate > best:
                best, best_design = candidate, design.detach().clone()
            else:
                design.copy_(best_design)
            history.append(best)
    with torch.no_grad():
        design.copy_(best_design)
        if history:
            history[-1] = float(score())
        else:
            history.append(float(score()))
    return best_design, history


def field_predictor(state: dict, layer: DifferentiableCSTAirfoil, device: torch.device):
    sampling = checkpoint_sampling(state)
    model = AnchoredBranchedUPT(**state["model_config"]).to(device)
    model.load_state_dict(state["model"])
    model.eval().requires_grad_(False)
    rng = np.random.default_rng(state["signature"]["training"]["seed"])
    anchors = fixed_volume_anchors(device, sampling["volume_anchors"], sampling["volume_box"], rng)
    queries = fixed_volume_anchors(device, sampling["volume_queries"], sampling["volume_box"], rng)

    def predict(design: torch.Tensor, raw_conditions: torch.Tensor) -> torch.Tensor:
        return evaluate_envelope(model, layer, design, raw_conditions, state["normalization"],
                                 anchors, queries, sampling, include_moment=True)

    return predict


def load_predictors(checkpoints: list[str], dataset_dir: str | Path, device: torch.device):
    """Load trusted checkpoints for one method, verify their common dataset before device allocation."""
    if not checkpoints:
        raise ValueError("Supply at least one trained checkpoint")
    root = Path(dataset_dir)
    normalization, info = validate_dataset(root)
    states, seeds, methods = [], set(), set()
    common_settings = None
    for path in checkpoints:
        state = torch.load(path, map_location="cpu", weights_only=False)
        if info != state["data_info"] or normalization != state["normalization"]:
            raise ValueError("Optimization dataset does not match the checkpoint's data and train-only moments")
        if state["flow_convention"] != FLOW_CONVENTION or state["fidelity"] != info["fidelity"]:
            raise ValueError("Checkpoint flow convention or solver fidelity mismatch")
        kind = state.get("kind", "ab_upt")
        expected_version = CHECKPOINT_FORMAT_VERSION if kind == "ab_upt" else 1
        signature = state["signature"]
        seed = signature["training"].get("seed")
        if (state.get("format_version") != expected_version or not state.get("training_source_sha256")
                or state.get("training_configuration_sha256") != signature_digest(signature)
                or signature["model"] != state["model_config"] or type(seed) is not int or seed < 0):
            raise ValueError("Invalid checkpoint version or training identity")
        if kind == "ab_upt":
            checkpoint_sampling(state)
        elif kind != "coefficient_mlp":
            raise ValueError("Unsupported surrogate model")
        settings = {**signature, "training": {k: v for k, v in signature["training"].items() if k != "seed"}}
        if (common_settings is not None and (settings != common_settings or
                state["training_source_sha256"] != states[0]["training_source_sha256"])):
            raise ValueError("Ensemble implementation and training settings must match except for seed")
        common_settings = settings
        seeds.add(seed)
        methods.add(kind)
        states.append(state)
    if len(seeds) != len(states) or len(methods) != 1:
        raise ValueError("An ensemble requires distinct training seeds and a single model family")
    frame = read_index(root / "index.csv")
    training = frame.loc[frame.split == "train"].drop_duplicates("airfoil_id")
    vectors = []
    layer = None
    for path in training.result_path:
        with np.load(root / path, allow_pickle=False) as sample:
            vector = torch.as_tensor(sample["cst_vector"], dtype=torch.float32)
            contour = torch.as_tensor(sample["geometry_xy"], dtype=torch.float32)
        if vector.shape != (18,) or len(contour) % 2 != 1:
            raise ValueError("Optimization requires the stored eight-weight-per-side canonical CST geometry")
        if layer is None:
            layer = DifferentiableCSTAirfoil(n_points_per_side=(len(contour) + 1) // 2)
        if (len(contour) != 2 * layer.n_points_per_side - 1
                or not torch.allclose(layer(vector), contour, atol=1e-6, rtol=0)):
            raise ValueError("Stored geometry does not match the differentiable CST basis")
        vectors.append(vector.numpy())
    if layer is None:
        raise ValueError("No training geometries")
    support = ShapeSupport(vectors, training.geometry_group.tolist(), normalization["cst_vector"])
    layer.to(device)
    predictors = [coefficient_predictor(state, device) if state.get("kind") == "coefficient_mlp"
                  else field_predictor(state, layer, device) for state in states]

    def predict(design, conditions):
        return torch.stack([member(design, conditions) for member in predictors])

    return predict, support, normalization["cst_vector"], {
        "kind": methods.pop(), "seeds": sorted(seeds), "dataset_fingerprint": info["fingerprint"],
        "checkpoints": [{"path": str(path), "sha256": sha256_file(Path(path)),
                         "seed": state["signature"]["training"]["seed"],
                         "configuration_sha256": state["training_configuration_sha256"]}
                        for path, state in zip(checkpoints, states, strict=True)]}


def main(checkpoint: str, dataset_dir: str | Path | None = None,
         initial_sample: str | None = None, *, members: list[str] | None = None,
         mission_config: str = "config/mission.uav.yaml", output: str | None = None,
         steps: int = 40, learning_rate: float = .002, objective: str | None = None,
         device: str | None = None) -> dict:
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if dataset_dir is None:
        dataset_dir = load_training_config("config/training.uav.yaml")["dataset_dir"]
    predict, support, bounds, provenance = load_predictors([checkpoint, *(members or [])], dataset_dir, device)
    schema = json.loads((Path(dataset_dir) / "schema.json").read_text())
    settings = yaml.safe_load(Path(mission_config).read_text())
    if objective is not None:
        settings["objective"] = objective
    mission = Mission.from_config(settings, schema["sampling"], schema["geometry"])
    if initial_sample is None:
        start = bounds["mean"]
    else:
        with np.load(initial_sample, allow_pickle=False) as sample:
            start = sample["cst_vector"]
    initial = torch.as_tensor(start, dtype=torch.float32, device=device)
    report = optimize_mission(predict, initial, mission, bounds, steps=steps,
                              learning_rate=learning_rate, support=support)
    report.update(model=provenance, mission=settings, steps=steps, learning_rate=learning_rate,
                  device=str(device), sampling=schema["sampling"])
    if output:
        target = Path(output)
        target.parent.mkdir(parents=True, exist_ok=True)
        _save_json_atomic(target, report)
    else:
        print(json.dumps(report, indent=2, allow_nan=False))
    return report


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Optimize a section at fixed lift using trusted local checkpoints")
    parser.add_argument("checkpoint")
    parser.add_argument("--member", action="append", dest="members", help="Additional seed of this method")
    parser.add_argument("--dataset-dir", help="Defaults to dataset_dir from config/training.uav.yaml")
    parser.add_argument("--initial-sample")
    parser.add_argument("--mission-config", default="config/mission.uav.yaml")
    parser.add_argument("--objective", choices=("nominal", "robust"))
    parser.add_argument("--output")
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--learning-rate", type=float, default=.002)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    try:
        main(**vars(parser.parse_args()))
    except InfeasibleDesign as error:
        parser.exit(2, f"Infeasible design: {error}\n")
