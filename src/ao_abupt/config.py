from __future__ import annotations

import hashlib
import math
from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    """Raised when the workflow configuration is incomplete or inconsistent."""


def read_config(path: str | Path) -> dict[str, Any]:
    """Read YAML; an optional `base:` file (relative to this one) is deep-merged underneath."""
    path = Path(path).expanduser().resolve()
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ConfigError(f"Configuration must be a YAML mapping: {path}")
    base = data.pop("base", None)
    return _merge(read_config(path.parent / base), data) if base else data


def _merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        both_dicts = isinstance(value, dict) and isinstance(merged.get(key), dict)
        merged[key] = _merge(merged[key], value) if both_dicts else value
    return merged


def config_sha256(path: str | Path) -> str:
    """Hash of the merged configuration, so editing a base invalidates its children."""
    return hashlib.sha256(yaml.safe_dump(read_config(path), sort_keys=True).encode()).hexdigest()


def load_config(path: str | Path) -> dict[str, Any]:
    path = Path(path).expanduser().resolve()
    cfg = read_config(path)

    required = ("project", "airfoils", "sampling", "mesh", "solver", "postprocess", "ab_upt")
    missing = [key for key in required if key not in cfg]
    if missing:
        raise ConfigError(f"Missing top-level configuration sections: {missing}")

    cfg = deepcopy(cfg)
    cfg["_config_path"] = str(path)
    cfg["_config_dir"] = str(path.parent)

    root = Path(cfg["project"]["root"])
    if not root.is_absolute():
        # Resolve the work directory relative to the directory from which the
        # command is launched, which makes the example config portable.
        root = (Path.cwd() / root).resolve()
    cfg["project"]["root"] = str(root)

    input_dir = Path(cfg["airfoils"]["input_dir"])
    if not input_dir.is_absolute():
        input_dir = (Path.cwd() / input_dir).resolve()
    cfg["airfoils"]["input_dir"] = str(input_dir)

    _validate(cfg)
    return cfg


def project_paths(cfg: dict[str, Any]) -> dict[str, Path]:
    root = Path(cfg["project"]["root"])
    return {
        "root": root,
        "airfoils": root / "airfoils",
        "meshes": root / "meshes",
        "cases": root / "cases",
        "results": root / "results",
        "dataset": root / "dataset",
        "logs": root / "logs",
        "manifests": root / "manifests",
    }


def ensure_project_dirs(cfg: dict[str, Any]) -> dict[str, Path]:
    paths = project_paths(cfg)
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths


def _validate(cfg: dict[str, Any]) -> None:
    sampling = cfg["sampling"]
    for key in ("reynolds", "mach", "alpha_deg", "turbulence_intensity"):
        bounds = sampling.get(key)
        if not isinstance(bounds, list) or len(bounds) != 2:
            raise ConfigError(f"sampling.{key} must be an increasing [min, max] pair")
        try:
            numeric_bounds = [float(bounds[0]), float(bounds[1])]
        except (TypeError, ValueError) as exc:
            raise ConfigError(f"sampling.{key} bounds must be numeric") from exc
        if not all(math.isfinite(v) for v in numeric_bounds) or numeric_bounds[0] >= numeric_bounds[1]:
            raise ConfigError(f"sampling.{key} must be an increasing [min, max] pair")
        sampling[key] = numeric_bounds

    if sampling["mach"][0] <= 0 or sampling["mach"][1] >= 1.0:
        raise ConfigError("This workflow is explicitly subsonic: require 0 < Mach < 1")
    for key in ("reynolds", "turbulence_intensity"):
        if sampling[key][0] <= 0:
            raise ConfigError(f"sampling.{key} must be positive")
    if int(sampling["cases_per_airfoil"]) < 1:
        raise ConfigError("cases_per_airfoil must be positive")
    thermo = sampling["thermodynamic_state"]
    for key in ("chord_m", "temperature_K", "pressure_Pa"):
        if key not in thermo or not math.isfinite(float(thermo[key])) or float(thermo[key]) <= 0:
            raise ConfigError(f"thermodynamic_state.{key} must be finite and positive")

    split = sampling["split_by_airfoil"]
    total = float(split["train"]) + float(split["validation"]) + float(split["test"])
    if any(not 0 <= float(v) <= 1 for v in split.values()):
        raise ConfigError("Split fractions must be in [0, 1]")
    if abs(total - 1.0) > 1e-8:
        raise ConfigError("sampling.split_by_airfoil fractions must sum to 1")

    if cfg["mesh"].get("quality_policy") != "wall_resolved_2d":
        raise ConfigError("mesh.quality_policy must be wall_resolved_2d")
    if cfg["airfoils"].get("use_cst_geometry") is not True or cfg["airfoils"].get("force_sharp_te") is not True:
        raise ConfigError("airfoils.use_cst_geometry and airfoils.force_sharp_te must be true "
                          "(the CFD geometry is the sharp-TE CST reconstruction)")
    if int(cfg["airfoils"]["cst_weights_per_side"]) < 3:
        raise ConfigError("Use at least 3 CST weights per side")

    if cfg["solver"]["family"] != "incompressible_steady_rans":
        raise ConfigError(
            "The only supported solver family is incompressible_steady_rans. "
            "Add a separate template for URANS rather than silently mixing model fidelities."
        )
    if sampling["mach"][1] > 0.2:
        raise ConfigError("The incompressible pilot is limited to Mach <= 0.2")

    if cfg["solver"]["turbulence_model"] not in {"kOmegaSST", "kOmegaSSTLM"}:
        raise ConfigError("Supported turbulence models: kOmegaSST, kOmegaSSTLM")
