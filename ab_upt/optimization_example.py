"""Gradient-based CST optimization over an operating envelope using trained AB-UPT."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .cst_torch import DifferentiableCSTAirfoil
from .dataset_adapter import fidelity_from_schema, integrate_surface_coefficients
from .model_2d_conditioned import AnchoredBranchedUPT
from .training import FLOW_CONVENTION, validate_dataset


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
) -> torch.Tensor:
    """Return `[n_conditions, 2]` with differentiable `[Cl, Cd]` values."""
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
        coefficients.append(
            integrate_surface_coefficients(cp, ctau, normals, ds, raw_condition)
        )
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
    history: list[float] = []

    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    for _ in range(steps):
        cl_cd = evaluate_envelope(
            model, cst_layer, design, raw_conditions, normalization, volume_anchors, volume_query, sampling
        )
        cl, cd = cl_cd[:, 0], cl_cd[:, 1]
        safe_cd = torch.clamp(cd, min=0.003)
        ratio = cl / safe_cd
        robust_objective = ratio.mean() - robustness_weight * ratio.std(unbiased=False)

        contour = cst_layer(design)
        # Smooth penalties prevent geometric collapse; production optimization
        # should add explicit thickness-at-x, leading-edge radius, and curvature
        # constraints appropriate to the application.
        surface_upper = contour[: cst_layer.n_points_per_side, 1].flip(0)
        surface_lower = contour[cst_layer.n_points_per_side - 1 :, 1]
        thickness = surface_upper - surface_lower
        thickness_penalty = torch.relu(0.004 - thickness[1:-1]).square().mean()
        drag_penalty = torch.relu(0.003 - cd).square().mean() * 1e4
        loss = -robust_objective + 1e3 * thickness_penalty + drag_penalty

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            design.clamp_(lower_bound, upper_bound)
            design[-1] = 0.0  # sharp TE topology used by the CFD campaign
        history.append(float(robust_objective.detach().cpu()))

    return design.detach(), history


def main(
    checkpoint: str,
    dataset_dir: str = "work/dataset",
    initial_sample: str | None = None,
) -> None:
    # Trusted local training checkpoint, including its train-only moments and
    # exact architecture. Legacy state-dict files do not encode a flow convention.
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    sampling = checkpoint_sampling(state)
    verified_normalization, data_info = validate_dataset(dataset_dir)
    if data_info != state["data_info"] or verified_normalization != state["normalization"]:
        raise ValueError("Optimization dataset does not match the checkpoint's data and train-only moments")
    normalization = state["normalization"]
    index = pd.read_csv(Path(dataset_dir) / "index.csv")
    reference_path = Path(index.loc[index["split"] == "train", "result_path"].iloc[0])
    if not reference_path.is_absolute():
        reference_path = Path(dataset_dir) / reference_path
    with np.load(reference_path, allow_pickle=False) as reference:
        vector = torch.from_numpy(reference["cst_vector"])
        contour = torch.from_numpy(reference["geometry_xy"])
    if vector.shape != (18,) or len(contour) % 2 != 1:
        raise ValueError("Optimization requires the stored eight-weight-per-side canonical CST geometry")
    cst_layer = DifferentiableCSTAirfoil(n_points_per_side=(len(contour) + 1) // 2)
    if not torch.allclose(cst_layer(vector), contour, atol=1e-6, rtol=0):
        raise ValueError("Stored geometry does not match the differentiable CST basis; do not optimize a different shape representation")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AnchoredBranchedUPT(**state["model_config"]).to(device)
    model.load_state_dict(state["model"])

    if initial_sample is None:
        initial = torch.as_tensor(normalization["cst_vector"]["mean"], device=device)
    else:
        with np.load(initial_sample, allow_pickle=False) as sample:
            initial = torch.from_numpy(sample["cst_vector"]).to(device)

    # Use observed training conditions to avoid silently extrapolating the
    # previous broad high-Mach example beyond this UAV campaign.
    conditions_frame = index[index["split"] == "train"]
    columns = ["reynolds", "mach", "alpha_deg", "turbulence_intensity"]
    conditions_frame = conditions_frame[columns].drop_duplicates()
    if conditions_frame.empty:
        raise ValueError("No training conditions available for the optimization envelope")
    chosen = np.linspace(0, len(conditions_frame) - 1, min(12, len(conditions_frame)), dtype=int)
    rows = []
    for condition in conditions_frame.iloc[chosen].to_dict("records"):
        alpha = np.deg2rad(condition["alpha_deg"])
        rows.append([np.log10(condition["reynolds"]), condition["mach"],
                     np.sin(alpha), np.cos(alpha), np.log10(condition["turbulence_intensity"])])
    conditions = torch.tensor(rows, dtype=torch.float32, device=device)
    optimized, history = optimize_cst(model, initial, conditions, normalization, sampling,
                                      state["signature"]["training"]["seed"], cst_layer)
    print("optimized CST:", optimized.cpu().numpy().tolist())
    print("final robust objective:", history[-1])


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("--dataset-dir", default="work/dataset")
    parser.add_argument("--initial-sample")
    args = parser.parse_args()
    main(args.checkpoint, args.dataset_dir, args.initial_sample)
