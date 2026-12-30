"""Shared error summaries for held-out predictions from any coefficient model."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ao_abupt.dataset import COEFFICIENT_COLUMNS, coverage_binning


def coefficient_errors(frame: pd.DataFrame, sampling: dict | None = None, *, seed: int = 2026) -> dict:
    """Give every related-geometry group one vote in the bootstrap."""
    if frame.empty or frame["case_id"].duplicated().any() or frame["geometry_group"].isna().any():
        raise ValueError("Expected nonempty results with unique cases and known geometry groups")
    errors = pd.DataFrame({key: (frame[f"pred_{key}"] - frame[key]).abs() for key in COEFFICIENT_COLUMNS})
    if not np.isfinite(errors.to_numpy()).all():
        raise ValueError("Nonfinite prediction or CFD label")
    groups = errors.groupby(frame.geometry_group).mean()
    rng = np.random.default_rng(seed)
    interval = None
    if len(groups) > 1:
        draws = rng.integers(len(groups), size=(2000, len(groups)))
        statistics = groups.to_numpy()[draws].mean(axis=1)
        interval = dict(zip(COEFFICIENT_COLUMNS, np.quantile(statistics, [.025, .975], axis=0).T.tolist()))
    result = {"cases": len(frame), "groups": len(groups), "mae": errors.mean().to_dict(),
              "worst_absolute_error": errors.max().to_dict(), "group_mean_mae": groups.mean().to_dict(),
              "group_mae_bootstrap_95": interval, "bootstrap_seed": seed,
              "mae_by_group": groups.to_dict(orient="index"),
              "nonpositive_predicted_drag": int((frame.pred_cd <= 0).sum())}
    if "family_group" in frame:
        known = frame.family_group.fillna("").ne("")
        result["mae_by_curated_family"] = errors[known].groupby(
            frame.loc[known, "family_group"]).mean().to_dict(orient="index")
    if sampling is not None:
        axes = coverage_binning({"sampling": sampling})["axes"]
        by_axis = {}
        for name, axis in axes.items():
            edges = axis["edges"]
            values = frame[name].to_numpy()
            indices = np.minimum(np.searchsorted(edges, values, side="right") - 1, axis["bins"] - 1)
            if np.any(values < edges[0]) or np.any(values > edges[-1]) or not np.isfinite(values).all():
                raise ValueError(f"Out-of-envelope evaluation {name}")
            by_axis[name] = []
            for index in range(axis["bins"]):
                part = errors[indices == index]
                by_axis[name].append({"bounds": edges[index:index + 2], "cases": len(part),
                                      "mae": part.mean().to_dict() if len(part) else None})
        result["by_condition"] = by_axis
    if "unfamiliar_shape" in frame:
        result["by_shape_support"] = {
            key: {"cases": int(mask.sum()), "mae": errors[mask].mean().to_dict() if mask.any() else None}
            for key, mask in (("familiar", frame.unfamiliar_shape.eq(False)),
                              ("unfamiliar", frame.unfamiliar_shape.eq(True)))
        }
    if "std_cd" in frame and frame["std_cd"].notna().all():
        result["ensemble"] = {
            key: {"mean_std": float(frame[f"std_{key}"].mean()),
                  "fraction_within_two_std": float((errors[key] <= 2 * frame[f"std_{key}"]).mean())}
            for key in COEFFICIENT_COLUMNS
        }
        result["spread_interpretation"] = "Empirical seed disagreement. Coverage has no calibration guarantee."
    return result
