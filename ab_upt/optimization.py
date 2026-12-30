"""Projected CST search with independent lift solves for each mission state."""
from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import torch

from .design_space import InfeasibleDesign, ShapeSupport, check_geometry
from .mission import Mission, evaluate_mission

Predictor = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


def _numpy(value: torch.Tensor) -> np.ndarray:
    return value.detach().cpu().numpy()


def score_design(predictor: Predictor, design: torch.Tensor, mission: Mission,
                 bounds: dict, support: ShapeSupport | None = None) -> dict:
    vector = _numpy(design)
    geometry = check_geometry(vector, mission.geometry, bounds)

    @torch.no_grad()
    def predict(conditions):
        return _numpy(predictor(design, torch.as_tensor(conditions, device=design.device, dtype=design.dtype)))

    report = evaluate_mission(mission, predict)
    if support is not None:
        report["shape_support"] = support.assess(vector)
    return dict(report, cst_vector=vector.tolist(), geometry=geometry)


def target_lift_gradient(predictor: Predictor, design: torch.Tensor, mission: Mission, score: dict) -> torch.Tensor:
    """Differentiate Cd(g, alpha(g)) using the local lift constraint.

    Within an active Tu branch dCd/dg|Cl = Cd_g - Cd_alpha / Cl_alpha * Cl_g.
    Each state uses a separate graph to bound memory with the full field model.
    """
    gradient = torch.zeros_like(design)
    for point, state in zip(mission.points, score["states"], strict=True):
        if not state["active"]:
            continue
        conditions = torch.as_tensor(point.conditions([state["alpha_deg"]]),
                                     dtype=design.dtype, device=design.device)
        values = predictor(design, conditions).reshape(-1, 3).mean(dim=0)
        direction = values[1] - state["dcd_dcl"] * values[0]
        if direction.requires_grad:
            delta, = torch.autograd.grad(direction, design, allow_unused=True)
            if delta is not None:
                gradient += point.energy_weight * delta
    if not torch.isfinite(gradient).all():
        raise FloatingPointError("Nonfinite target-lift design gradient")
    return gradient


def optimize_mission(predictor: Predictor, initial: torch.Tensor, mission: Mission, bounds: dict,
                     *, steps: int = 40, learning_rate: float = .002, max_backtracks: int = 5,
                     support: ShapeSupport | None = None) -> dict:
    """Minimize profile energy, retaining only feasible, fully re-evaluated improvements."""
    if (steps < 0 or max_backtracks < 0 or not math.isfinite(learning_rate) or learning_rate <= 0
            or not initial.is_floating_point()):
        raise ValueError("Expected a floating-point design and valid optimization settings")
    design = torch.nn.Parameter(initial.detach().clone())
    best = start = score_design(predictor, design, mission, bounds, support)
    lower, upper = (design.new_tensor(bounds[name]) for name in ("min", "max"))
    optimizer = torch.optim.Adam([design], lr=learning_rate)
    history = [{"step": 0, "energy_j_per_m": best["energy_j_per_m"], "accepted": True}]
    reason = "step_limit"
    for step in range(1, steps + 1):
        previous = design.detach().clone()
        optimizer.zero_grad(set_to_none=True)
        design.grad = target_lift_gradient(predictor, design, mission, best) / start["energy_j_per_m"]
        design.grad[-1] = 0
        optimizer.step()
        with torch.no_grad():
            proposal = design.clamp(lower, upper)
            proposal[-1] = 0
            accepted = False
            rejected = []
            for trial in range(max_backtracks + 1):
                candidate = torch.lerp(previous, proposal, .5**trial)
                if torch.equal(candidate, previous):
                    rejected.append("projected step is zero")
                    break
                try:
                    score = score_design(predictor, candidate, mission, bounds, support)
                except InfeasibleDesign as error:
                    rejected.append(str(error))
                    continue
                if score["energy_j_per_m"] < best["energy_j_per_m"]:
                    best = score
                    design.copy_(candidate)
                    accepted = True
                    break
                rejected.append("no energy improvement")
            history.append({"step": step, "energy_j_per_m": best["energy_j_per_m"],
                            "accepted": accepted, "rejected_trials": rejected})
            if not accepted:
                design.copy_(previous)
                reason = "no_feasible_improvement"
                break
    final = score_design(predictor, design.detach(), mission, bounds, support)
    history[-1]["energy_j_per_m"] = final["energy_j_per_m"]
    return {"initial": start, "best": final, "history": history, "stopping_reason": reason,
            "verified_by_cfd": False}
