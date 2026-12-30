"""Exercise the actual pinned pilot catalog without running OpenFOAM or consuming any CFD labels."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from ab_upt.design_space import InfeasibleDesign, check_geometry
from ao_abupt.config import load_config
from ao_abupt.dataset import coverage_binning, read_index, training_support
from ao_abupt.doe import generate_manifest
from ao_abupt.prepare import prepare_airfoils


@pytest.fixture(scope="module")
def pilot(tmp_path_factory):
    config = load_config(Path(__file__).resolve().parents[1] / "config/workflow.uav.yaml")
    config["project"]["root"] = str(tmp_path_factory.mktemp("catalog"))
    prepare_airfoils(config)
    manifest = read_index(generate_manifest(config))
    return config, manifest


def test_pilot_coverage_depends_on_repeat_conditions_and_order(pilot):
    config, manifest = pilot
    assert len(manifest) == 1920 and manifest.airfoil_id.nunique() == 120
    assert manifest.groupby("split").geometry_group.nunique().to_dict() == {
        "train": 72, "validation": 13, "test": 11}
    key = str(config["project"]["random_seed"])
    order = [hashlib.sha256((key + name).encode()).hexdigest() for name in manifest.airfoil_id]
    scheduled = manifest.assign(schedule_key=order).sort_values(["condition_index", "schedule_key"])
    bins = coverage_binning(config)
    early, threshold, before, first, complete = [
        training_support(scheduled.iloc[:n], bins, config["campaign"]) for n in (100, 400, 433, 434, 480)
    ]
    assert not early["passed"] and early["train_occupied_bins"] == 48
    assert sum(early["supported_groups"].values()) == 0
    assert not threshold["passed"] and threshold["train_occupied_bins"] == 83
    assert threshold["supported_groups"] == {"train": 27, "validation": 6, "test": 6}
    assert not before["passed"] and before["supported_groups"]["validation"] == 7
    assert first["passed"] and first["supported_groups"] == {"train": 50, "validation": 8, "test": 8}
    assert first["train_occupied_bins"] == 84
    assert complete["passed"] and complete["train_occupied_bins"] == 84


def test_planned_cst_box_allows_crossing_but_optimizer_rejects_it(pilot):
    _, manifest = pilot
    vectors = [json.loads((Path(directory) / "metadata.json").read_text())["cst_vector"]
               for directory in manifest.loc[manifest.split == "train", "airfoil_dir"].unique()]
    lo, hi = np.min(vectors, axis=0), np.max(vectors, axis=0)
    bounds = {"min": lo, "max": hi}
    check_geometry(np.mean(vectors, axis=0), bounds=bounds)
    crossing = np.r_[lo[:8], hi[8:16], 0., 0.]
    assert np.all(lo <= crossing) and np.all(crossing <= hi)
    with pytest.raises(InfeasibleDesign, match="cross"):
        check_geometry(crossing, bounds=bounds)
