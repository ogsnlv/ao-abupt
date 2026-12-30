"""Joint coverage must expose missing regions despite unchanged marginal ranges."""
from __future__ import annotations

from itertools import product

import pandas as pd
import pytest

from ao_abupt.campaign import campaign_coverage, coverage_binning
from ao_abupt.dataset import training_support


def configuration():
    return {"sampling": {"reynolds": [200000., 1000000.], "alpha_deg": [-4., 10.],
                         "turbulence_intensity": [.001, .005]}}


def test_training_gate_counts_distinct_conditions_per_shape_and_all_joint_bins():
    options = {"minimum_conditions_per_geometry": 4, "minimum_supported_groups": {"train": 1},
               "minimum_train_bin_fraction": .9}
    bins = coverage_binning(configuration())
    frame = pd.DataFrame([
        {"airfoil_id": str(i), "geometry_group": "related", "split": "train",
         "reynolds": re, "mach": .03, "alpha_deg": alpha, "turbulence_intensity": tu}
        for i, (re, alpha, tu) in enumerate(product(
            (220000., 350000., 520000., 850000.), (-3., -1., 1., 3., 5., 7., 9.), (.0012, .0022, .0042)))
    ])
    report = training_support(pd.concat([frame] * 4), bins, options)
    assert not report["passed"] and report["train_occupied_bins"] == 84
    assert report["supported_groups"]["train"] == 0
    frame["airfoil_id"] = "one-shape"
    assert not training_support(frame.iloc[:74], bins, options)["passed"]
    assert training_support(frame, bins, options)["passed"]


def test_entire_low_re_high_alpha_hole_is_visible_despite_unchanged_ranges():
    # This independent condition grid has three geometries per split and all
    # joint bins populated. Withhold one corner without removing any extreme.
    frame = pd.DataFrame([
        {"case_id": str(i), "airfoil_id": f"{split}-{geometry}",
         "geometry_group": f"{split}-{geometry}", "split": split,
         "status": "extracted", "reynolds": re, "alpha_deg": alpha,
         "turbulence_intensity": tu, "mach": re * 1.43e-7}
        for i, (split, geometry, re, alpha, tu) in enumerate(product(
            ("train", "validation", "test"), range(3),
            (220000., 350000., 520000., 850000.), (-3., -1., 1., 3., 5., 7., 9.),
            (.0012, .0022, .0042),
        ))
    ])
    bins = coverage_binning(configuration())
    complete = campaign_coverage(frame, bins, {})
    corner = (frame.reynolds < 300000) & (frame.alpha_deg >= 8)
    frame.loc[corner, "status"] = "failed"
    missing = campaign_coverage(frame, bins, {})
    assert missing["accepted_ranges"] == complete["accepted_ranges"]
    assert corner.mean() < .04 and (~corner).sum() > 100
    assert all(value["group_counts"]["accepted"] == 3 for value in missing["by_split"].values())
    assert not complete["joint_condition_coverage"]["unsupported_planned_bins"]
    joint = missing["joint_condition_coverage"]
    assert joint["binning"] == bins
    assert len(joint["unsupported_planned_bins"]) == 3
    assert not joint["unplanned_bins"]
    for entry in joint["bins"]:
        if entry["unsupported_planned_bin"]:
            assert entry["indices"][:2] == [0, 6]
            assert entry["case_counts"]["planned"] == entry["case_counts"]["failed"] == 9
            assert entry["case_counts"]["accepted"] == 0
            assert entry["group_counts"]["planned"] == 9
    assert all(len(values) == 3 for values in joint["unsupported_planned_bins_by_split"].values())
    assert any("conditional on CFD QC" in text for text in missing["limitations"])


def test_counts_distinguish_unattempted_mesh_failure_and_pending_extraction():
    statuses = ["planned", "case_created", "running", "complete", "extracted",
                "failed", "extraction_failed", "mesh_failed"]
    frame = pd.DataFrame([
        {"case_id": str(i), "airfoil_id": "one-parent", "geometry_group": "one-group",
         "split": "train", "status": status, "reynolds": 250000., "alpha_deg": 9.,
         "turbulence_intensity": .002, "mach": .035}
        for i, status in enumerate(statuses)
    ])
    report = campaign_coverage(frame, coverage_binning(configuration()), {})
    counts = report["counts"]["case_counts"]
    assert counts == {"planned": 8, "attempted": 6, "accepted": 1, "failed": 3,
                      "unattempted": 2, "pending_after_attempt": 2, "mesh_failed": 1,
                      "cfd_attempted": 5}
    assert counts["planned"] == counts["attempted"] + counts["unattempted"]
    assert counts["attempted"] == counts["accepted"] + counts["failed"] + counts["pending_after_attempt"]
    assert report["counts"]["group_counts"]["planned"] == 1
    assert len(report["joint_condition_coverage"]["unplanned_bins"]) == 83
    assert not report["joint_condition_coverage"]["unsupported_planned_bins"]


def test_boundary_points_belong_to_exactly_one_bin_and_outliers_are_not_dropped():
    bins = coverage_binning(configuration())
    rows = []
    for i, point in enumerate(("lower", "internal", "upper")):
        row = {"case_id": str(i), "airfoil_id": str(i), "geometry_group": str(i),
               "split": "train", "status": "extracted", "mach": .03}
        for name, axis in bins["axes"].items():
            row[name] = axis["edges"][{"lower": 0, "internal": 1, "upper": -1}[point]]
        rows.append(row)
    frame = pd.DataFrame(rows)
    report = campaign_coverage(frame, bins, {})
    populated = [entry for entry in report["joint_condition_coverage"]["bins"] if entry["case_counts"]["planned"]]
    assert [entry["indices"] for entry in populated] == [[0, 0, 0], [1, 1, 1], [3, 6, 2]]
    assert sum(entry["case_counts"]["accepted"] for entry in populated) == 3
    frame.loc[0, "reynolds"] = 199999
    with pytest.raises(ValueError, match="outside predeclared coverage bounds"):
        campaign_coverage(frame, bins, {})
