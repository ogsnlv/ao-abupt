"""A small coefficient-only control using the exact same QC-accepted cases as the field model."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ao_abupt.campaign import _training_source_hashes
from ao_abupt.dataset import read_index
from ao_abupt.geometry_catalog import sha256_file

from .training import (
    _restore_rng,
    _rng_state,
    _save_checkpoint,
    _save_json_atomic,
    seed_everything,
    signature_digest,
    validate_dataset,
)


class CoefficientMLP(nn.Module):
    """Predict normalized Cl, Cd and quarter-chord Cm from 18 CST and five condition features."""

    def __init__(self, width: int = 96):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(23, width), nn.SiLU(), nn.Linear(width, width),
                                    nn.SiLU(), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 3))

    def forward(self, data: torch.Tensor) -> torch.Tensor:
        return self.layers(data)


def _normalize(value, moment):
    return (value - value.new_tensor(moment["mean"])) / value.new_tensor(moment["std"])


def _split_data(root, frame, normalization, device):
    samples = []
    for row in frame.itertuples():
        with np.load(root / row.result_path, allow_pickle=False) as sample:
            samples.append([sample[key] for key in ("cst_vector", "condition", "coefficients")])
    design, conditions, labels = [
        _normalize(torch.as_tensor(np.stack(values), device=device, dtype=torch.float32), normalization[name])
        for name, values in zip(("cst_vector", "condition", "coefficients"), zip(*samples), strict=True)
    ]
    return torch.cat([design, conditions], dim=-1), labels


def coefficient_predictor(state: dict, device: torch.device):
    if state.get("kind") != "coefficient_mlp" or state.get("format_version") != 1:
        raise ValueError("Unsupported coefficient model checkpoint")
    model = CoefficientMLP(**state["model_config"]).to(device)
    model.load_state_dict(state["model"])
    model.eval().requires_grad_(False)
    stats = state["normalization"]

    def predict(design: torch.Tensor, conditions: torch.Tensor) -> torch.Tensor:
        x = torch.cat([_normalize(design, stats["cst_vector"]).expand(len(conditions), -1),
                       _normalize(conditions, stats["condition"])], dim=-1)
        y = model(x)
        return y * y.new_tensor(stats["coefficients"]["std"]) + y.new_tensor(stats["coefficients"]["mean"])

    return predict


def train_coefficients(config: dict) -> dict:
    """Select a checkpoint solely by validation loss. Held-out scoring is a separate command."""
    started = time.monotonic()
    root, output = Path(config["dataset_dir"]), Path(config["output_dir"])
    checkpoint, metrics = output / "best.pt", output / "metrics.json"
    normalization, info = validate_dataset(root)
    frame = read_index(root / "index.csv")
    options = config["training"]
    seed = int(options["seed"])
    seed_everything(seed)
    device = torch.device(options["device"])
    controls = {"width": 96, "batch_size": 32, "learning_rate": .001, "weight_decay": .0001}
    custom = config.get("coefficient_model", {})
    if set(custom) - controls.keys():
        raise ValueError("Unknown coefficient model training option")
    controls.update(custom)
    epochs = int(options["epochs"])
    patience = options.get("early_stopping_patience")
    min_epochs = int(options.get("min_epochs", 1))
    batch_size = int(controls["batch_size"])
    if (not 1 <= min_epochs <= epochs or batch_size < 1 or int(controls["width"]) < 1 or seed < 0
            or not 0 < controls["learning_rate"] < float("inf")
            or not 0 <= controls["weight_decay"] < float("inf")
            or (patience is not None and int(patience) < 1)):
        raise ValueError("Invalid coefficient model training schedule")
    train_x, train_y = _split_data(root, frame.loc[frame.split == "train"], normalization, device)
    val_x, val_y = _split_data(root, frame.loc[frame.split == "validation"], normalization, device)
    model_config = {"width": int(controls["width"])}
    model = CoefficientMLP(**model_config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(controls["learning_rate"]),
                                  weight_decay=float(controls["weight_decay"]))
    sources = _training_source_hashes()
    signature = {"model": model_config, "training": {"seed": seed, "epochs": epochs,
                 "min_epochs": min_epochs, "early_stopping_patience": patience, **controls}}
    identity = {"format_version": 1, "kind": "coefficient_mlp", "model_config": model_config,
                "data_info": info, "normalization": normalization, "signature": signature,
                "flow_convention": info["flow_convention"], "fidelity": info["fidelity"],
                "training_source_sha256": sources, "training_configuration_sha256": signature_digest(signature)}
    best, best_epoch, history = float("inf"), 0, []
    output.mkdir(parents=True, exist_ok=True)
    if checkpoint.is_file():
        state = torch.load(checkpoint, map_location=device, weights_only=False)
        if any(state.get(key) != value for key, value in identity.items()):
            raise ValueError("Incompatible coefficient checkpoint. Use a fresh output directory.")
        best, best_epoch = state["best_validation_loss"], state["best_epoch"]
        if metrics.is_file():
            result = json.loads(metrics.read_text())
            if (result["status"] != "completed" or result["checkpoint_sha256"] != sha256_file(checkpoint)
                    or result["data_info"] != info or result["best_epoch"] != best_epoch
                    or result["best_validation_loss"] != best):
                raise ValueError("Completed coefficient metrics disagree with checkpoint")
            return dict(result, checkpoint=str(checkpoint))
        # If interrupted, replay the short tail since the last validation improvement.
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        history = state["history"]
        _restore_rng(state["rng"])
    elif metrics.exists():
        raise ValueError("Missing completed coefficient checkpoint")
    for epoch in range(best_epoch + 1, epochs + 1):
        model.train()
        total = 0.
        for rows in torch.randperm(len(train_x), device=device).split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = (model(train_x[rows]) - train_y[rows]).square().mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite coefficient training loss")
            loss.backward()
            optimizer.step()
            total += loss.item() * len(rows)
        model.eval()
        with torch.no_grad():
            validation = (model(val_x) - val_y).square().mean().item()
        if not np.isfinite(validation):
            raise FloatingPointError("Nonfinite coefficient validation loss")
        history.append({"epoch": epoch, "training_loss": total / len(train_x), "validation_loss": validation})
        if validation < best:
            best, best_epoch = validation, epoch
            _save_checkpoint(checkpoint, {**identity, "model": model.state_dict(), "best_epoch": epoch,
                             "best_validation_loss": validation, "optimizer": optimizer.state_dict(),
                             "rng": _rng_state(device), "history": history})
        if patience is not None and epoch >= min_epochs and epoch - best_epoch >= int(patience):
            break
    report = {"status": "completed", "kind": "coefficient_mlp", "best_epoch": best_epoch,
              "best_validation_loss": best, "epochs_completed": len(history), "history": history,
              "parameter_count": sum(p.numel() for p in model.parameters()), "device": str(device),
              "elapsed_seconds": time.monotonic() - started, "data_info": info,
              "checkpoint": str(checkpoint), "checkpoint_sha256": sha256_file(checkpoint)}
    _save_json_atomic(metrics, report)
    return report
