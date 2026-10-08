"""Minimal CAD-conditioned training-step example for the 2D AB-UPT model."""
from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from .dataset_adapter import (
    ABUPTAirfoilDataset,
    collate_single,
    integrate_surface_coefficients,
)
from .model_2d_conditioned import AnchoredBranchedUPT


def field_loss(prediction: dict[str, torch.Tensor], target: dict[str, torch.Tensor]) -> torch.Tensor:
    mse = nn.MSELoss()
    # Anchors deliberately have no labels. They form the mesh-independent latent
    # simulation context; CFD mesh points are query locations with supervision.
    weights = {
        "surface_query_pressure": 1.0,
        "surface_query_wallshearstress": 1.0,
        "volume_query_pressure": 0.5,
        "volume_query_velocity": 1.0,
        "volume_query_vorticity": 0.5,
    }
    return sum(weights[key] * mse(prediction[key], target[key]) for key in weights)


def coefficient_loss(
    dataset: ABUPTAirfoilDataset,
    prediction: dict[str, torch.Tensor],
    auxiliary: dict,
) -> torch.Tensor:
    if not auxiliary["surface_full_coverage"]:
        raise ValueError("Coefficient loss requires all surface queries")

    cp = dataset.denormalize("surface_cp", prediction["surface_query_pressure"])
    ctau = dataset.denormalize(
        "surface_ctau", prediction["surface_query_wallshearstress"]
    )
    predicted = integrate_surface_coefficients(
        cp,
        ctau,
        auxiliary["surface_query_normal"].to(cp.device),
        auxiliary["surface_query_ds_over_c"].to(cp.device),
        auxiliary["condition_raw"].to(cp.device),
    )
    reference = auxiliary["coefficients"][:2].to(cp.device)  # [Cl, Cd]
    scales = torch.tensor([0.5, 0.02], device=cp.device)
    return torch.mean(((predicted - reference) / scales) ** 2)


def main(dataset_dir: str = "work/dataset") -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = ABUPTAirfoilDataset(Path(dataset_dir), split="train", surface_queries=None)
    loader = DataLoader(dataset, batch_size=1, shuffle=True, collate_fn=collate_single)
    model = AnchoredBranchedUPT(
        ndim=2,
        input_dim=2,
        output_dim_surface=3,
        output_dim_volume=4,
        condition_dim=5,
        radius=0.25,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=5e-2)

    model.train()
    for batch in loader:
        model_input = {
            key: value.to(device) if isinstance(value, torch.Tensor) else value
            for key, value in batch["model_input"].items()
        }
        target = {key: value.to(device) for key, value in batch["target"].items()}
        prediction = model(**model_input)
        loss_fields = field_loss(prediction, target)
        loss_coefficients = coefficient_loss(dataset, prediction, batch["auxiliary"])
        loss = loss_fields + 0.05 * loss_coefficients
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        print(
            f"loss={loss.item():.5f} fields={loss_fields.item():.5f} "
            f"coeff={loss_coefficients.item():.5f}"
        )
        break


if __name__ == "__main__":
    main()
