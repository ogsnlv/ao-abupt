"""Predeclared, bounded numerical/experimental validation before a CFD campaign.

The supplied configuration fixes numerical methods; this driver changes only
the prescribed geometry, physical state, grid/domain study and run timeouts.
It never modifies acceptance thresholds in response to simulation results.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import shutil
import signal
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .case import render_case
from .config import (
    ConfigError,
    config_sha256,
    ensure_project_dirs,
    load_config,
    project_paths,
    solver_case_timeout,
)
from .dataset import verify_file
from .doe import _case_id
from .extract import extract_case
from .geometry_catalog import sha256_file
from .mesh import MAX_ASPECT_RATIO, _mesh_files, build_meshes
from .physics import (
    FLOW_CONVENTION,
    first_cell_height_for_y_plus,
    geometric_grading_for_first_cell,
    solver_family_metadata,
    state_from_re_ma,
    sutherland_dynamic_viscosity,
)
from .prepare import prepare_airfoils
from .runner import _owned_sessions, _run_one, _session_members, case_lock_live, terminate_session

MESH_TOLERANCES = {"cl": 0.01, "cd": 0.0005, "cm": 0.002}
REFERENCE_TOLERANCES = {"cl": 0.05, "cd": 0.002}
LIMITATIONS = [
    "Reference comparisons use engineering pilot tolerances, not experimental uncertainty bounds.",
    "Nominal UIUC E387 coordinates, CST fitting and sharp-TE closure differ from the measured E387(E) specimen.",
    "Atmosphere is assumed at 101325 Pa and 288.15 K; exact wind-tunnel Mach and atmospheric state are unavailable.",
    "Freestream turbulence intensity and integral length scale are uncertain; the Tu variant is sensitivity evidence, not fitted calibration.",
    "Reynolds numbers above approximately 5e5 are not experimentally validated by this study.",
    "The mesh/domain checks apply to the selected E387 condition, not every geometry or separated-flow condition.",
]
CELL_KEYS = (
    "surface_cells_upper_le", "surface_cells_upper_te", "surface_cells_lower_le",
    "surface_cells_lower_te", "wake_cells", "radial_cells",
)
DOMAIN_FACTORS = {"upstream": 1.4, "normal": 1.4, "downstream": 55.0 / 40.0}


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def _signature(value: dict) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def prescribed_studies(domain_surface_le_cells: int | None = None) -> list[dict]:
    common = {"geometry": "e387", "reynolds": 300289.0, "alpha_deg": 4.0,
              "turbulence_intensity": 0.0008, "resolution_factor": 1.0, "enlarged_domain": False}
    studies = [
        dict(common, name="e387_coarse", resolution_factor=0.7),
        dict(common, name="e387_medium"),
        dict(common, name="e387_fine", resolution_factor=1.4),
        dict(common, name="e387_domain", enlarged_domain=True),
        dict(common, name="e387_secondary", reynolds=500094.0, alpha_deg=4.02),
        dict(common, name="e387_tu", turbulence_intensity=0.0015),
        dict(common, name="naca0012_zero", geometry="naca0012", reynolds=500000.0, alpha_deg=0.0),
        dict(common, name="naca0012_positive", geometry="naca0012", reynolds=500000.0, alpha_deg=4.0),
    ]
    if domain_surface_le_cells is not None:
        # A separate baseline keeps wall discretization identical across the
        # domain pair while leaving the campaign grid study unchanged.
        studies[3]["surface_le_cells"] = domain_surface_le_cells
        studies.insert(3, dict(common, name="e387_domain_baseline",
                               surface_le_cells=domain_surface_le_cells))
    return studies


def _positive_number(value: object, name: str, *, integer: bool = False) -> float | int:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be finite and positive") from exc
    if isinstance(value, bool) or not math.isfinite(number) or number <= 0:
        raise ValueError(f"{name} must be finite and positive")
    if integer:
        if not number.is_integer():
            raise ValueError(f"{name} must be an integer")
        return int(number)
    return number


def _log_series(log_growth: float, count: int) -> float:
    """Log of 1 + g + ... + g**(N-1), without overflowing the powers."""
    if log_growth == 0:
        return math.log(count)
    if log_growth < 0:
        return math.log(-math.expm1(count * log_growth)) - math.log(-math.expm1(log_growth))

    def log_expm1(value: float) -> float:
        return value + math.log1p(-math.exp(-value)) if value > 50 else math.log(math.expm1(value))

    return log_expm1(count * log_growth) - log_expm1(log_growth)


def _extend_geometric_grid(length: float, new_length: float, count: int,
                           growth: float, first_width: float) -> dict:
    """Choose the nearest series count, then preserve its first interval.

    Rounding the count perturbs per-cell growth. This is an approximate
    continuation of the spacing distribution, not a fixed inner mesh.
    """
    if growth == 1:
        continuous_count = new_length / first_width
    else:
        argument = new_length * (growth - 1) / first_width
        if argument <= -1:
            raise ValueError("Enlarged domain exceeds the finite length of the baseline contracting grid")
        continuous_count = math.log1p(argument) / math.log(growth)
    new_count = max(2, round(_positive_number(continuous_count, "extended grid count")))
    target = math.log(new_length / first_width)
    lo, hi = -64.0, 64.0
    if not _log_series(lo, new_count) < target < _log_series(hi, new_count):
        raise ValueError("Enlarged domain requires unsupported geometric grading")
    for _ in range(120):
        mid = (lo + hi) / 2
        if _log_series(mid, new_count) < target:
            lo = mid
        else:
            hi = mid
    log_growth = (lo + hi) / 2
    try:
        new_growth, grading = math.exp(log_growth), math.exp(log_growth * (new_count - 1))
    except OverflowError as exc:
        raise ValueError("Enlarged domain requires nonfinite geometric grading") from exc
    _positive_number(grading, "extended grid grading")
    return {
        "baseline_length_m": length, "enlarged_length_m": new_length,
        "baseline_cells": count, "continuous_enlarged_cells": continuous_count,
        "enlarged_cells": new_count, "baseline_first_width_m": first_width,
        "enlarged_first_width_m": new_length * math.exp(-_log_series(log_growth, new_count)),
        "baseline_cell_expansion_ratio": growth, "enlarged_cell_expansion_ratio": new_growth,
        "baseline_overall_grading": growth ** (count - 1), "enlarged_overall_grading": grading,
        "cell_expansion_ratio_relative_change": new_growth / growth - 1,
    }


def _validation_settings(base: dict) -> dict:
    section = base.get("validation", {})
    if not isinstance(section, dict):
        raise ConfigError("validation must be a mapping")
    solver = base["solver"]
    case_timeout = solver_case_timeout(solver)
    default_timeout = 3600 if case_timeout is None else min(3600, case_timeout)
    timeout = _positive_number(section.get("case_timeout_seconds", default_timeout),
                               "validation.case_timeout_seconds")
    refined_timeout = _positive_number(section.get("refined_case_timeout_seconds", timeout),
                                       "validation.refined_case_timeout_seconds")
    iterations = _positive_number(section.get("max_iterations", solver["max_iterations"]),
                                  "validation.max_iterations", integer=True)
    mesh = base["mesh"]
    domains, enlarged, factors = {}, {}, {}
    for axis, default in DOMAIN_FACTORS.items():
        key = f"domain_{axis}_chords"
        domains[key] = _positive_number(mesh[key], f"mesh.{key}")
        factor = _positive_number(section.get(f"domain_{axis}_factor", default),
                                  f"validation.domain_{axis}_factor")
        if factor <= 1:
            raise ValueError(f"validation.domain_{axis}_factor must be greater than 1")
        factors[axis] = factor
        enlarged[key] = _positive_number(domains[key] * factor, f"enlarged mesh.{key}")
    if domains["domain_downstream_chords"] <= 1:
        raise ValueError("mesh.domain_downstream_chords must exceed the trailing edge at 1 chord")
    counts = {key: _positive_number(mesh[key], f"mesh.{key}", integer=True) for key in CELL_KEYS}
    if any(value < 4 for value in counts.values()):
        raise ValueError("Mesh cell counts must be at least 4")
    coarse_floor = None
    if "coarse_min_radial_cells" in section:
        coarse_floor = _positive_number(section["coarse_min_radial_cells"],
                                        "validation.coarse_min_radial_cells", integer=True)
        if not 4 <= coarse_floor <= counts["radial_cells"]:
            raise ValueError("validation.coarse_min_radial_cells must be between 4 and mesh.radial_cells")
    domain_le_cells = None
    if "domain_surface_le_cells" in section:
        domain_le_cells = _positive_number(section["domain_surface_le_cells"],
                                           "validation.domain_surface_le_cells", integer=True)
        if domain_le_cells < max(counts["surface_cells_upper_le"], counts["surface_cells_lower_le"]):
            raise ValueError("validation.domain_surface_le_cells cannot coarsen the campaign leading-edge grid")
    chord = 0.3048
    sizing_reynolds = _positive_number(base["sampling"]["reynolds"][1], "sampling.reynolds maximum")
    first_width = first_cell_height_for_y_plus(
        reynolds=sizing_reynolds, chord_m=chord,
        target_y_plus=_positive_number(mesh["target_y_plus"], "mesh.target_y_plus"),
        safety_factor=_positive_number(mesh["first_cell_safety_factor"], "mesh.first_cell_safety_factor"),
    )
    radius = max(domains["domain_upstream_chords"], domains["domain_normal_chords"]) * chord
    new_radius = max(enlarged["domain_upstream_chords"], enlarged["domain_normal_chords"]) * chord
    radial_growth, _ = geometric_grading_for_first_cell(radius, counts["radial_cells"], first_width)
    actual_first_width = radius * math.exp(-_log_series(math.log(radial_growth), counts["radial_cells"]))
    radial = _extend_geometric_grid(radius, new_radius, counts["radial_cells"], radial_growth, actual_first_width)
    # Match the actual mesh renderer: it uses the target first height and its
    # uniform-grid fallback, not a separately configurable radial grading.
    actual_growth, actual_grading = geometric_grading_for_first_cell(
        new_radius, radial["enlarged_cells"], first_width)
    radial.update(enlarged_cell_expansion_ratio=actual_growth, enlarged_overall_grading=actual_grading,
                  enlarged_first_width_m=new_radius * math.exp(-_log_series(math.log(actual_growth),
                                                                           radial["enlarged_cells"])),
                  cell_expansion_ratio_relative_change=actual_growth / radial_growth - 1,
                  target_first_cell_height_m=first_width)
    wake_grading = _positive_number(mesh["wake_grading"], "mesh.wake_grading")
    wake_growth = math.exp(math.log(wake_grading) / (counts["wake_cells"] - 1))
    wake_length = (domains["domain_downstream_chords"] - 1) * chord
    wake_first = wake_length * math.exp(-_log_series(math.log(wake_growth), counts["wake_cells"]))
    wake = _extend_geometric_grid(wake_length, (enlarged["domain_downstream_chords"] - 1) * chord,
                                  counts["wake_cells"], wake_growth, wake_first)
    return {"case_timeout_seconds": timeout, "max_iterations": iterations,
            "refined_case_timeout_seconds": refined_timeout,
            "first_cell_sizing_reynolds": sizing_reynolds,
            "coarse_min_radial_cells": coarse_floor,
            "domain_surface_le_cells": domain_le_cells,
            "domain_enlargement": {
                "method": "nearest continuous geometric-series count; solve grading for baseline first interval",
                "coordinate_factors": factors, "baseline_domain_chords": domains,
                "enlarged_domain_chords": enlarged, "radial": radial, "wake": wake,
                "limitations": [
                    "Integer counts change per-cell growth; this does not preserve exact inner mesh points.",
                    "Radial length uses the renderer's maximum upstream/normal radius, not each curved mesh edge.",
                    "The renderer's uniform radial fallback can make the first interval smaller than its target.",
                    "Enlarging the domain also changes turbulence decay and boundary-flow effects.",
                ],
            }}


def _scaled_counts(mesh: dict, study: dict, settings: dict) -> tuple[dict, dict | None]:
    """Keep the wall-normal floor explicit in the plan and the affected study."""
    factor = study["resolution_factor"]
    counts = {key: max(4, round(int(mesh[key]) * factor)) for key in CELL_KEYS}
    floor = settings["coarse_min_radial_cells"]
    if study["name"] != "e387_coarse" or floor is None:
        return counts, None
    nominal = counts["radial_cells"]
    counts["radial_cells"] = max(floor, nominal)
    return counts, {
        "study": study["name"], "nominal_factor": factor, "coarse_min_radial_cells": floor,
        "nominal_radial_cells": nominal, "effective_counts": dict(counts),
        "anisotropic": counts["radial_cells"] != nominal,
        "limitation": "When the radial floor binds, a single grid refinement ratio does not apply.",
    }


def study_config(base: dict, root: Path, study: dict, inputs: Path) -> dict:
    settings = _validation_settings(base)
    if "surface_le_cells" in study and study["surface_le_cells"] != settings["domain_surface_le_cells"]:
        raise ValueError("Study surface_le_cells must match validation.domain_surface_le_cells")
    config = deepcopy(base)
    config.pop("_config_path", None)
    config.pop("_config_dir", None)
    config["project"]["root"] = str(root / study["name"])
    config["airfoils"].update(input_dir=str(inputs),
                               naca_codes=["0012"] if study["geometry"] == "naca0012" else [],
                               include_glob="none/*.dat" if study["geometry"] == "naca0012" else "e387.dat")
    for key in ("augmentation", "expected_pinned_sources", "import_manifest_sha256", "family_groups"):
        config["airfoils"].pop(key, None)
    config["airfoils"]["expected_geometries"] = 1
    # Inherit real campaign bounds used for worst-Re mesh sizing. The
    # prescribed case is constructed directly, without a fictitious DOE range.
    config["sampling"]["thermodynamic_state"].update(
        chord_m=0.3048, temperature_K=288.15, pressure_Pa=101325.0)
    counts, policy = _scaled_counts(base["mesh"], study, settings)
    config["mesh"].update(counts)
    paired_domain = settings["domain_surface_le_cells"] is not None and study["name"] in {
        "e387_domain_baseline", "e387_domain"}
    if paired_domain:
        for key in ("surface_cells_upper_le", "surface_cells_lower_le"):
            config["mesh"][key] = settings["domain_surface_le_cells"]
    if study["enlarged_domain"]:
        matching = settings["domain_enlargement"]
        config["mesh"].update(matching["enlarged_domain_chords"],
                               radial_cells=matching["radial"]["enlarged_cells"],
                               wake_cells=matching["wake"]["enlarged_cells"],
                               wake_grading=matching["wake"]["enlarged_overall_grading"])
    # Runtime changes never alter QoI or residual acceptance thresholds.
    timeout_key = "refined_case_timeout_seconds" if study["resolution_factor"] > 1 else "case_timeout_seconds"
    config["solver"]["case_timeout_seconds"] = settings[timeout_key]
    config["solver"]["max_iterations"] = settings["max_iterations"]
    config.setdefault("validation", {})["study_metadata"] = {
        "effective_caps": {key: config["solver"][key] for key in ("case_timeout_seconds", "max_iterations")},
        "domain_enlargement": settings["domain_enlargement"] if study["enlarged_domain"] else None,
    }
    if policy is not None:
        config["validation"]["study_metadata"]["grid_refinement_policy"] = policy
    if paired_domain:
        config["validation"]["study_metadata"]["matched_domain_pair"] = {
            "baseline": "e387_domain_baseline", "enlarged": "e387_domain",
            "surface_le_cells": settings["domain_surface_le_cells"],
            "campaign_bridge": "e387_medium",
            "limitation": "Matching wall discretization does not preserve exact interior mesh points.",
        }
    config["solver"]["purge_write"] = 0  # Retain every validation field snapshot.
    config["postprocess"]["store_raw_openfoam_case"] = True
    return config


def validation_mesh_estimates(base: dict) -> dict[str, float]:
    """Estimate the widest wake cell relative to the wall spacing for each study."""
    settings = _validation_settings(base)
    estimates = {}
    for study in prescribed_studies(settings["domain_surface_le_cells"]):
        config = study_config(base, Path("."), study, Path("."))
        mesh = config["mesh"]
        chord = config["sampling"]["thermodynamic_state"]["chord_m"]
        length = (float(mesh["domain_downstream_chords"]) - 1) * chord
        count = mesh["wake_cells"]
        grading = float(mesh["wake_grading"])
        first = length * math.exp(-_log_series(math.log(grading) / (count - 1), count))
        height = settings["domain_enlargement"]["radial"]["target_first_cell_height_m"]
        estimates[study["name"]] = first * max(1., grading) / height
    bad = [f"{name} ({value:.0f})" for name, value in estimates.items()
           if not math.isfinite(value) or value > MAX_ASPECT_RATIO]
    if bad:
        raise ValueError(f"Estimated wake aspect ratio exceeds {MAX_ASPECT_RATIO}: " + ", ".join(bad))
    return estimates


def prescribed_row(config: dict, study: dict, metadata: dict, airfoil_dir: Path) -> dict:
    thermo = config["sampling"]["thermodynamic_state"]
    temperature = float(thermo["temperature_K"])
    gas_constant = float(thermo["gas_constant_J_kgK"])
    density = 101325.0 / (gas_constant * temperature)
    sound_speed = math.sqrt(float(thermo["gamma"]) * gas_constant * temperature)
    mu = sutherland_dynamic_viscosity(temperature, float(thermo["sutherland_As"]), float(thermo["sutherland_Ts_K"]))
    mach = study["reynolds"] * mu / (density * float(thermo["chord_m"]) * sound_speed)
    state = state_from_re_ma(
        reynolds=study["reynolds"], mach=mach, alpha_deg=study["alpha_deg"],
        turbulence_intensity=study["turbulence_intensity"],
        turbulent_length_scale_over_c=float(config["sampling"]["turbulent_length_scale_over_c"]),
        chord_m=float(thermo["chord_m"]), temperature_K=temperature,
        gamma=float(thermo["gamma"]), gas_constant_J_kgK=gas_constant,
        sutherland_As=float(thermo["sutherland_As"]), sutherland_Ts_K=float(thermo["sutherland_Ts_K"]),
    ).as_dict()
    row = {"case_id": _case_id(metadata["airfoil_id"], state),
           "airfoil_id": metadata["airfoil_id"], "airfoil_name": metadata["name"],
           "geometry_sha256": metadata["geometry_sha256"], "geometry_group": metadata["airfoil_id"],
           "airfoil_dir": str(airfoil_dir), "split": "validation_study",
           "condition_index": 0, "status": "case_created", "study": study["name"]}
    for key, value in state.items():
        if isinstance(value, (tuple, list)):
            row.update({f"{key}_{index}": component for index, component in enumerate(value)})
        else:
            row[key] = value
    return row


def _reference_inputs(directory: Path) -> tuple[dict, dict]:
    metadata = json.loads((directory / "metadata.json").read_text())
    provenance = json.loads((directory / "download_provenance.json").read_text())
    expected = {row["file"]: row["sha256"] for row in provenance["files"]}
    expected["e387_clean.csv"] = metadata["derived_csv"]["sha256"]
    for name in ("e387.dat", "e387_clean.csv", "e387_c_drg.txt"):
        if sha256_file(directory / name) != expected[name]:
            raise ValueError(f"Reference checksum mismatch: {directory / name}")
    frame = pd.read_csv(directory / "e387_clean.csv")
    reference = {}
    for name, reynolds, alpha in (("e387_medium", 300289., 4.), ("e387_secondary", 500094., 4.02)):
        chosen = frame[(frame.reynolds == reynolds) & (frame.alpha_deg == alpha)]
        if len(chosen) != 1:
            raise ValueError(f"Expected one exact measured reference row for {name}")
        reference[name] = chosen.iloc[0].to_dict()
    files = ("metadata.json", "download_provenance.json", "e387.dat", "e387_clean.csv",
             "e387_c_drg.txt", "ATTRIBUTION.txt", "GPL.TXT", "COPYRIGHT_AND_TERMS.html", "MANIFEST.html")
    hashes = {name: sha256_file(directory / name) for name in files}
    return reference, hashes


REFERENCE_DIRECTORY = Path(__file__).resolve().parents[2] / "data/reference/uiuc_e387_vol4"


def _validation_plan(config_path: Path, base: dict) -> dict:
    settings = _validation_settings(base)
    studies = prescribed_studies(settings["domain_surface_le_cells"])
    reference, reference_hashes = _reference_inputs(REFERENCE_DIRECTORY)
    from .campaign import SOURCE_IDENTITY_SCHEMA_VERSION, _cfd_source_hashes
    sources = _cfd_source_hashes()
    criteria = {"medium_fine_absolute": MESH_TOLERANCES, "domain_absolute": MESH_TOLERANCES,
                "reference_absolute": REFERENCE_TOLERANCES,
                "naca_zero_absolute": {"cl": 0.005, "cm": 0.002}, "naca_positive_cl_min": 0.0,
                "all_studies_require_qc_and_extraction": True,
                "coarse_grid_and_tu_coefficient_deltas_are_informational": True}
    identity = {"schema_version": SOURCE_IDENTITY_SCHEMA_VERSION,
                "campaign_configuration_sha256": config_sha256(config_path),
                "base_config_sha256": config_sha256(config_path),
                "cfd_source_sha256": sources, "reference_sha256": reference_hashes,
                "studies": studies, "criteria": criteria,
                "effective_validation_caps": {key: settings[key] for key in ("case_timeout_seconds", "max_iterations")},
                "domain_enlargement": settings["domain_enlargement"]}
    if settings["refined_case_timeout_seconds"] != settings["case_timeout_seconds"]:
        identity["effective_validation_caps"]["refined_case_timeout_seconds"] = settings["refined_case_timeout_seconds"]
    if settings["domain_surface_le_cells"] is not None:
        identity["domain_comparison"] = {
            "baseline": "e387_domain_baseline", "enlarged": "e387_domain",
            "surface_le_cells": settings["domain_surface_le_cells"],
            "campaign_bridge": "e387_medium",
            "bridge_absolute": MESH_TOLERANCES,
            "bridge_required": True,
            "direct_campaign_domain_absolute": MESH_TOLERANCES,
            "direct_campaign_domain_required": True,
        }
    if settings["coarse_min_radial_cells"] is not None:
        coarse = next(study for study in studies if study["name"] == "e387_coarse")
        _, policy = _scaled_counts(base["mesh"], coarse, settings)
        identity["grid_refinement_policy"] = policy
    return dict(identity, study_signature=_signature(identity), reference_rows=reference,
                limitations=LIMITATIONS, atmosphere={"pressure_Pa": 101325., "temperature_K": 288.15,
                "chord_m": 0.3048}, first_cell_sizing_reynolds=settings["first_cell_sizing_reynolds"],
                campaign_mesh=base["mesh"], campaign_solver=base["solver"],
                mesh_timeout_seconds=900, case_timeout_seconds=settings["case_timeout_seconds"],
                max_iterations=settings["max_iterations"])


def prepare_validation(config_path: str | Path, root: str | Path) -> tuple[dict, list[dict]]:
    """Save the predeclared plan and render cases, without executing OpenFOAM."""
    config_path, root = Path(config_path).resolve(), Path(root).resolve()
    base = load_config(config_path)
    plan = _validation_plan(config_path, base)
    signature, studies = plan["study_signature"], plan["studies"]
    root.mkdir(parents=True, exist_ok=True)
    plan_path = root / "study_plan.json"
    if plan_path.exists():
        saved = json.loads(plan_path.read_text())
        if saved.get("schema_version") != plan["schema_version"]:
            raise ValueError("Unsupported validation plan schema; use a new validation root and revalidate")
        if saved != plan:
            raise ValueError("Validation inputs, source or criteria changed; use a new validation root")
    elif any((root / study["name"]).exists() for study in studies):
        raise ValueError("Unowned study directories exist without a validation plan; use a fresh root")
    inputs = root / "inputs"
    inputs.mkdir(exist_ok=True)
    for name, digest in plan["reference_sha256"].items():
        target = inputs / name
        if target.exists() and sha256_file(target) != digest:
            raise ValueError(f"Saved reference changed: {target}")
        if not target.exists():
            shutil.copyfile(REFERENCE_DIRECTORY / name, target)
    _write_json(plan_path, plan)
    descriptors = []
    for study in studies:
        config = study_config(base, root, study, inputs)
        paths = ensure_project_dirs(config)
        signature_path = paths["root"] / "configuration_signature.json"
        config_signature = _signature(config)
        if signature_path.exists() and json.loads(signature_path.read_text())["sha256"] != config_signature:
            raise ValueError(f"Study configuration changed: {paths['root']}")
        _write_json(signature_path, {"sha256": config_signature, "study_signature": signature})
        config_file = paths["root"] / "workflow_config.yaml"
        config_file.write_text(yaml.safe_dump(config, sort_keys=False))
        index = pd.read_csv(prepare_airfoils(config))
        if len(index) != 1:
            raise ValueError(f"Expected one fresh geometry in {study['name']}")
        airfoil_dir = paths["airfoils"] / str(index.iloc[0].airfoil_id)
        metadata = json.loads((airfoil_dir / "metadata.json").read_text())
        row = prescribed_row(config, study, metadata, airfoil_dir)
        case = paths["cases"] / row["case_id"]
        if not case.exists():
            build_meshes(config, execute=False)
            render_case(row, case, paths["meshes"] / row["airfoil_id"], config)
            pd.DataFrame([row]).to_csv(paths["manifests"] / "cases.csv", index=False)
        elif json.loads((case / "case.json").read_text()).get("study") != study["name"]:
            raise ValueError(f"Existing case does not belong to study: {case}")
        mesh = paths["meshes"] / row["airfoil_id"]
        initial_inputs = [case / "case.json", case / "Allrun", mesh / "Allmesh",
                          airfoil_dir / "metadata.json", airfoil_dir / "geometry.npz"]
        for directory in (case / "0", case / "constant", case / "system", mesh / "system"):
            initial_inputs.extend(path for path in directory.iterdir() if path.is_file())
        hashes = {str(path.relative_to(paths["root"])): sha256_file(path) for path in initial_inputs}
        receipt = paths["root"] / "rendered_inputs_sha256.json"
        if receipt.exists() and json.loads(receipt.read_text()) != hashes:
            raise ValueError(f"Rendered validation inputs changed: {paths['root']}")
        _write_json(receipt, hashes)
        descriptors.append({"study": study, "config": config, "case_dir": str(case),
                            "airfoil_id": row["airfoil_id"], "study_signature": signature,
                            "configuration_sha256": config_signature})
    return plan, descriptors


def _fidelity(family: str, turbulence_model: str) -> dict:
    if turbulence_model not in {"kOmegaSST", "kOmegaSSTLM"}:
        raise ValueError(f"Unsupported validation turbulence model: {turbulence_model}")
    metadata = solver_family_metadata(family)
    return {"solver_family": family, "turbulence_model": turbulence_model,
            "pressure_convention": metadata["pressure_convention"],
            "wall_shear_convention": metadata["wall_shear_convention"]}


def _verify_npz(path: Path, family: str, turbulence_model: str) -> dict:
    with np.load(path, allow_pickle=False) as sample:
        for key, expected in _fidelity(family, turbulence_model).items():
            if key not in sample or sample[key].shape != () or str(sample[key].item()) != expected:
                raise ValueError(f"Validation sample has incompatible {key}; expected {expected}")
        if (sample["qc_passed"].shape != () or sample["qc_passed"].dtype.kind != "b"
                or sample["qc_passed"].item() is not True or sample["flow_convention"].shape != ()
                or sample["flow_convention"].item() != FLOW_CONVENTION):
            raise ValueError("Extracted validation sample lacks accepted QC/current flow convention")
        for name in sample.files:
            if np.issubdtype(sample[name].dtype, np.number) and not np.isfinite(sample[name]).all():
                raise ValueError(f"Nonfinite validation sample field {name}")
        values = sample["coefficients"].tolist()
        if sample["coefficients"].shape != (3,) or sample["coefficients"].dtype.kind != "f":
            raise ValueError("Validation sample must contain Cl, Cd and Cm")
    return dict(zip(("cl", "cd", "cm"), values))


def _evidence_hashes(descriptor: dict) -> dict[str, str]:
    paths = project_paths(descriptor["config"])
    case = Path(descriptor["case_dir"])
    target = paths["results"] / f"{case.name}.npz"
    mesh = paths["meshes"] / descriptor["airfoil_id"]
    airfoil = paths["airfoils"] / descriptor["airfoil_id"]
    evidence = [target, target.with_suffix(".json"), case / "qc.json", case / "case.json",
                case / "Allrun", paths["root"] / "workflow_config.yaml",
                paths["root"] / "configuration_signature.json", paths["root"] / "rendered_inputs_sha256.json",
                mesh / "mesh_parameters.json", mesh / "log.checkMesh", mesh / "Allmesh",
                airfoil / "metadata.json", airfoil / "geometry.npz"]
    for directory in (case / "0", case / "constant", case / "system", mesh / "system"):
        evidence.extend(path for path in directory.iterdir() if path.is_file())
    evidence.extend(path for path in case.glob("log.*") if path.is_file())
    for function in ("forceCoeffs", "yPlus"):
        evidence.extend((case / "postProcessing" / function).glob("*/*.dat"))
    return {str(path.relative_to(paths["root"])): sha256_file(path) for path in evidence}


def _saved_study(descriptor: dict) -> dict | None:
    """Validate all identities and use the serialized coefficients for comparisons."""
    config = descriptor["config"]
    paths = project_paths(config)
    result_path = paths["root"] / "study_result.json"
    if not result_path.exists():
        return None
    result = json.loads(result_path.read_text())
    identity = {"name": descriptor["study"]["name"], "study_signature": descriptor["study_signature"],
                "configuration_sha256": descriptor["configuration_sha256"]}
    for key, expected in identity.items():
        if result.get(key) != expected:
            raise ValueError(f"Stored study result has a different {key}")
    if result.get("status") in {"stopped", "failed"}:
        return result
    if result.get("status") != "accepted":
        raise ValueError("Stored study result has unknown status")
    case = Path(descriptor["case_dir"])
    target = paths["results"] / f"{case.name}.npz"
    if result.get("result_path") != str(target):
        raise ValueError("Stored study result path differs from the prescribed case")
    family, model = config["solver"]["family"], config["solver"]["turbulence_model"]
    coefficients = _verify_npz(target, family, model)
    if result.get("coefficients") != coefficients:
        raise ValueError("Stored study coefficients disagree with verified sample")
    if not result.get("artifact_sha256") or result["artifact_sha256"] != _evidence_hashes(descriptor):
        raise ValueError("Stored validation artifact changed or missing from evidence")
    mesh = paths["meshes"] / descriptor["airfoil_id"]
    parameters = json.loads((mesh / "mesh_parameters.json").read_text())
    if (parameters.get("check_mesh_accepted") is not True or parameters != result.get("mesh_parameters")
            or parameters.get("poly_mesh_sha256") != _mesh_files(mesh)
            or (case / "constant/polyMesh").resolve() != (mesh / "constant/polyMesh").resolve()):
        raise ValueError("Stored validation mesh evidence changed")
    extraction = json.loads(target.with_suffix(".json").read_text())
    qc = json.loads((case / "qc.json").read_text())
    row = json.loads((case / "case.json").read_text())
    verify_file(target, dict(row, **coefficients, result_sha256=extraction["result_sha256"]),
                _fidelity(family, model))
    if (qc != result.get("qc") or qc.get("passed") is not True or extraction != result.get("extraction")
            or extraction.get("qc_passed") is not True or extraction.get("case_id") != case.name
            or extraction.get("airfoil_id") != descriptor["airfoil_id"]
            or extraction.get("result_sha256") != sha256_file(target)
            or extraction.get("result_path") != str(target)
            or result.get("fidelity") != _fidelity(family, model)
            or any(extraction.get(key) != value for key, value in _fidelity(family, model).items())
            or any(float(np.float32(extraction["reference_coefficients"][key])) != value
                   for key, value in coefficients.items())):
        raise ValueError("Stored validation QC or extraction differs from verified sample")
    return dict(result, coefficients=coefficients)


def _screen_meshes(descriptors: list[dict], stopped: Callable[[], bool]) -> dict:
    """All grids must pass the actual mesh policy before a single solver starts."""
    screen = {}
    for descriptor in descriptors:
        if stopped():
            break
        name = descriptor["study"]["name"]
        try:
            case = Path(descriptor["case_dir"])
            if case_lock_live(case / ".running"):
                raise RuntimeError(f"A solver still owns {case}")
            mesh, = build_meshes(descriptor["config"], execute=True, timeout_seconds=900,
                                 airfoil_ids={descriptor["airfoil_id"]}, stopped=stopped)
            parameters = json.loads((mesh / "mesh_parameters.json").read_text())
            if parameters.get("check_mesh_accepted") is not True:
                raise RuntimeError("Missing mesh approval")
            screen[name] = {"status": "passed", "metrics": parameters["check_mesh"]}
        except (OSError, RuntimeError, ValueError, KeyError) as error:
            screen[name] = {"status": "stopped" if stopped() else "failed", "error": repr(error)}
    return screen


def _execute_study(descriptor: dict, stopped: Callable[[], bool]) -> dict:
    study, config = descriptor["study"], descriptor["config"]
    paths = ensure_project_dirs(config)
    result_path = paths["root"] / "study_result.json"
    previous = _saved_study(descriptor)
    if previous and previous["status"] in {"accepted", "failed"}:
        return previous
    result = {"name": study["name"], "study_signature": descriptor["study_signature"],
              "configuration_sha256": descriptor["configuration_sha256"], "status": "stopped"}
    case = Path(descriptor["case_dir"])
    try:
        if stopped():
            return result
        if case_lock_live(case / ".running"):
            raise RuntimeError(f"A solver still owns {case}")
        outcome = _run_one(str(case), config, force=False)
        result["qc"] = outcome["qc"]
        if outcome["qc"].get("passed") is not True:
            raise ValueError(f"Validation CFD failed QC: {outcome['qc'].get('reasons')}")
        if stopped():
            return result
        target = paths["results"] / f"{case.name}.npz"
        extraction = extract_case(case, target, config)
        coefficients = _verify_npz(target, config["solver"]["family"], config["solver"]["turbulence_model"])
        for key, expected in _fidelity(config["solver"]["family"], config["solver"]["turbulence_model"]).items():
            if extraction.get(key) != expected:
                raise ValueError(f"Extraction report disagrees with study {key}")
        if extraction.get("qc_passed") is not True:
            raise ValueError("Validation extraction did not accept current QC")
        mesh = paths["meshes"] / descriptor["airfoil_id"]
        result.update(status="accepted", coefficients=coefficients, extraction=extraction,
                      fidelity=_fidelity(config["solver"]["family"], config["solver"]["turbulence_model"]),
                      result_path=str(target), mesh_parameters=json.loads((mesh / "mesh_parameters.json").read_text()),
                      geometry_source=str(paths["airfoils"] / descriptor["airfoil_id"]),
                      artifact_sha256=_evidence_hashes(descriptor))
    except Exception as error:  # noqa: BLE001 - retain every failed study; never admit it to the gate
        result.update(status="stopped" if stopped() else "failed", error=repr(error))
    finally:
        _write_json(result_path, result)
    return result


def assess_results(plan: dict, results: dict[str, dict]) -> dict:
    checks = []
    for study in plan["studies"]:
        result = results.get(study["name"], {})
        checks.append({"name": study["name"] + ":qc_and_extraction", "required": True,
                       "passed": result.get("status") == "accepted" and result.get("qc", {}).get("passed") is True})

    def compare(name: str, left: str, right: str, limits: dict, required: bool = True):
        a, b = results.get(left, {}).get("coefficients"), results.get(right, {}).get("coefficients")
        delta = {key: abs(float(a[key]) - float(b[key])) for key in limits} if a and b else None
        checks.append({"name": name, "required": required, "absolute_differences": delta,
                       "tolerances": limits, "passed": delta is not None and all(delta[key] <= limits[key] for key in limits)})

    compare("medium_fine", "e387_medium", "e387_fine", plan["criteria"]["medium_fine_absolute"])
    domain_pair = plan.get("domain_comparison")
    if domain_pair is not None:
        compare("domain_baseline_bridge", domain_pair["campaign_bridge"], domain_pair["baseline"],
                domain_pair["bridge_absolute"])
        compare("domain_from_campaign_medium", domain_pair["campaign_bridge"], domain_pair["enlarged"],
                domain_pair["direct_campaign_domain_absolute"])
    compare("domain", domain_pair["baseline"] if domain_pair else "e387_medium",
            domain_pair["enlarged"] if domain_pair else "e387_domain", plan["criteria"]["domain_absolute"])
    compare("coarse_medium_information", "e387_coarse", "e387_medium", MESH_TOLERANCES, False)
    compare("turbulence_sensitivity_information", "e387_medium", "e387_tu", MESH_TOLERANCES, False)
    for name, reference in plan["reference_rows"].items():
        coefficients = results.get(name, {}).get("coefficients")
        delta = {key: abs(float(coefficients[key]) - float(reference[key])) for key in REFERENCE_TOLERANCES} if coefficients else None
        checks.append({"name": name + ":experimental_comparison", "required": True,
                       "absolute_errors": delta, "tolerances": plan["criteria"]["reference_absolute"],
                       "passed": delta is not None and all(delta[key] <= plan["criteria"]["reference_absolute"][key] for key in delta)})
    zero = results.get("naca0012_zero", {}).get("coefficients")
    checks.append({"name": "naca0012_symmetry", "required": True,
                   "passed": zero is not None and abs(zero["cl"]) <= .005 and abs(zero["cm"]) <= .002,
                   "tolerances": plan["criteria"]["naca_zero_absolute"], "coefficients": zero})
    positive = results.get("naca0012_positive", {}).get("coefficients")
    checks.append({"name": "naca0012_positive_incidence", "required": True,
                   "passed": positive is not None and positive["cl"] > 0, "coefficients": positive})
    report = {"pilot_accepted": all(check["passed"] for check in checks if check["required"]),
            "solver_family": plan.get("campaign_solver", {}).get("family"),
            "turbulence_model": plan.get("campaign_solver", {}).get("turbulence_model"),
            "study_signature": plan["study_signature"],
            "campaign_configuration_sha256": plan["campaign_configuration_sha256"],
            "base_config_sha256": plan["base_config_sha256"],
            "schema_version": plan["schema_version"],
            "cfd_source_sha256": plan["cfd_source_sha256"],
            "checks": checks, "criteria": plan["criteria"], "limitations": LIMITATIONS,
            "first_cell_sizing_reynolds": plan["first_cell_sizing_reynolds"],
            "reference_sha256": plan["reference_sha256"],
            "results": results}
    if domain_pair is not None:
        report["domain_comparison"] = domain_pair
    if "effective_validation_caps" in plan:
        report["effective_validation_caps"] = plan["effective_validation_caps"]
    if "grid_refinement_policy" in plan:
        report["grid_refinement_policy"] = plan["grid_refinement_policy"]
    return report


def verify_validation_gate(config_path: str | Path, gate_path: Path, gate: dict) -> None:
    """Rebuild the decision from the prescribed studies without publishing or running anything."""
    root = gate_path.resolve().parent
    base = load_config(config_path)
    plan = _validation_plan(Path(config_path).resolve(), base)
    if gate.get("status") != "passed" or gate.get("study_signature") != plan["study_signature"]:
        raise RuntimeError("Validation gate lacks a matching completed study plan")
    if json.loads((root / "study_plan.json").read_text()) != plan:
        raise RuntimeError("Saved validation plan differs from current inputs")
    results = {}
    for study in plan["studies"]:
        config = study_config(base, root, study, root / "inputs")
        paths = project_paths(config)
        airfoils = list(paths["airfoils"].glob("*/metadata.json"))
        if len(airfoils) != 1:
            raise RuntimeError(f"Missing or ambiguous validation geometry for {study['name']}")
        metadata = json.loads(airfoils[0].read_text())
        row = prescribed_row(config, study, metadata, airfoils[0].parent)
        case = paths["cases"] / row["case_id"]
        stored = json.loads((case / "case.json").read_text())
        if any(stored.get(key) != value for key, value in row.items()):
            raise RuntimeError(f"Validation case differs from prescribed state: {case}")
        descriptor = {"study": study, "config": config, "case_dir": str(case),
                      "airfoil_id": row["airfoil_id"], "study_signature": plan["study_signature"],
                      "configuration_sha256": _signature(config)}
        result = _saved_study(descriptor)
        if not result or result["status"] != "accepted":
            raise RuntimeError(f"Required validation evidence missing for {study['name']}")
        results[study["name"]] = result
    verified = assess_results(plan, results)
    if not verified["pilot_accepted"] or gate != dict(verified, status="passed"):
        raise RuntimeError("Validation gate disagrees with verified study results")


def configured_validation_root(config_path: str | Path) -> Path:
    """Use the gate's directory for standalone validation and the integrated pipeline."""
    cfg = load_config(config_path)
    gate = cfg.get("campaign", {}).get("validation_gate")
    if not gate or Path(gate).name != "validation_gate.json":
        raise ValueError("Set campaign.validation_gate to a validation_gate.json path or supply a root")
    return Path(gate).resolve().parent


def run_validation(config_path: str, root: str | Path | None = None, jobs: int = 2,
                   prepare_only: bool = False, stopped: Callable[[], bool] | None = None) -> dict:
    """Standalone runs stop on SIGTERM/SIGINT; an embedding driver passes `stopped` instead."""
    if jobs not in (1, 2, 3):
        raise ValueError("Validation jobs must be 1, 2 or 3")
    root_path = configured_validation_root(config_path) if root is None else Path(root).resolve()
    root_path.mkdir(parents=True, exist_ok=True)
    with (root_path / ".validation.lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("Another validation driver owns this root") from error
        plan, descriptors = prepare_validation(config_path, root_path)
        initial_gate = assess_results(plan, {})
        initial_gate["status"] = "prepared" if prepare_only else "running"
        gate_path = root_path / "validation_gate.json"
        if prepare_only:
            # A dictionary preview cannot make a decision about an existing CFD run.
            if not gate_path.exists():
                _write_json(gate_path, initial_gate)
            return initial_gate
        if os.environ.get("WM_PROJECT_VERSION") != "v2512":
            raise RuntimeError("Source scripts/environment.sh before running validation")
        _write_json(gate_path, initial_gate)
        signalled = False

        def is_stopped() -> bool:
            return signalled or (stopped is not None and stopped())

        def request_stop(_signum, _frame):
            nonlocal signalled
            signalled = True

        handlers = {} if stopped is not None else {
            sig: signal.signal(sig, request_stop) for sig in (signal.SIGTERM, signal.SIGINT)}
        results, active, sessions = {}, {}, set()
        iterator = iter(descriptors)
        exhausted = False
        try:
            estimates = validation_mesh_estimates(load_config(config_path))
            screen = _screen_meshes(descriptors, is_stopped)
            _write_json(root_path / "mesh_screen.json", {"estimated_wake_aspect_ratios": estimates,
                                                           "studies": screen})
            if (is_stopped() or len(screen) != len(descriptors)
                    or any(row["status"] != "passed" for row in screen.values())):
                report = assess_results(plan, {})
                report.update(status="stopped" if is_stopped() else "failed", mesh_screen=screen,
                              pilot_accepted=False)
                _write_json(root_path / "study_report.json", report)
                _write_json(root_path / "validation_gate.json", report)
                return report
            with ThreadPoolExecutor(max_workers=jobs) as executor:
                while active or not exhausted:
                    sessions = {value for value in sessions if _session_members(value)} | _owned_sessions()
                    if is_stopped():
                        exhausted = True
                        for session in sessions:
                            terminate_session(session, grace_seconds=2)
                    while len(active) < jobs and not exhausted and not is_stopped():
                        try:
                            descriptor = next(iterator)
                        except StopIteration:
                            exhausted = True
                            break
                        active[executor.submit(_execute_study, descriptor, is_stopped)] = descriptor["study"]["name"]
                    if not active:
                        break
                    done, _ = wait(active, timeout=1, return_when=FIRST_COMPLETED)
                    for future in done:
                        name = active.pop(future)
                        try:
                            results[name] = future.result()
                        except Exception as error:  # noqa: BLE001 - isolate failures while draining owned children
                            results[name] = {"name": name, "status": "failed", "error": repr(error)}
                        _write_json(root_path / "study_report.json", assess_results(plan, results))
            report = assess_results(plan, results)
            report["status"] = "stopped" if is_stopped() else "passed" if report["pilot_accepted"] else "failed"
            if is_stopped():
                report["pilot_accepted"] = False
            _write_json(root_path / "study_report.json", report)
            _write_json(root_path / "validation_gate.json", report)
            return report
        finally:
            if is_stopped():
                for session in sessions | _owned_sessions():
                    terminate_session(session, grace_seconds=2)
            for sig, handler in handlers.items():
                signal.signal(sig, handler)
