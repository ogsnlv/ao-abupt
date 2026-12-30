import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from ao_abupt.airfoil import prepare_airfoil, write_dat
from ao_abupt.config import load_config, read_config
from ao_abupt.cst import coordinates_from_cst
from ao_abupt.doe import generate_manifest
from ao_abupt.geometry_catalog import geometry_groups, sha256_file
from ao_abupt.naca import naca4_coordinates
from ao_abupt.prepare import prepare_airfoils


@pytest.fixture
def catalog_config(tmp_path: Path):
    template = Path(__file__).resolve().parent / "fixtures" / "workflow.minimal.yaml"
    cfg = read_config(template)
    cfg["project"]["root"] = str(tmp_path / "work")
    cfg["airfoils"]["input_dir"] = str(tmp_path / "raw")
    cfg["airfoils"]["naca_codes"] = ["0012", "2412", "4412"]
    cfg["sampling"]["cases_per_airfoil"] = 4
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return load_config(path)


def test_preparation_detects_changed_import_source(tmp_path, catalog_config):
    source = tmp_path / "database"
    source.mkdir()
    write_dat(source / "naca0012.dat", "NACA0012", naca4_coordinates("0012"))
    output = source  # a pinned import: files plus the manifest recording their hashes
    (output / "import_manifest.json").write_text(json.dumps({
        "source": {"kind": "fixture"},
        "selected": [{"source_file": "naca0012.dat",
                      "source_sha256": sha256_file(output / "naca0012.dat")}]}))
    with (output / "naca0012.dat").open("a") as stream:
        stream.write("\nchanged bytes\n")
    catalog_config["airfoils"]["input_dir"] = str(output)
    catalog_config["airfoils"]["naca_codes"] = []
    with pytest.raises(RuntimeError, match="All candidate"):
        prepare_airfoils(catalog_config)
    report = json.loads((Path(catalog_config["project"]["root"]) / "logs" /
                         "preparation_rejections.json").read_text())
    assert "hash differs" in report[0]["reason"]


def test_cst_geometry_matches_conditioning_exactly(catalog_config):
    cfg = {**catalog_config["airfoils"], "use_cst_geometry": True}
    foil = prepare_airfoil("fixture", [naca4_coordinates("2412")], "fixture", cfg)
    np.testing.assert_array_equal(
        foil.contour, coordinates_from_cst(foil.cst, n_points_per_side=cfg["points_per_side"])
    )
    assert foil.cst.te_thickness == 0
    assert foil.metadata()["geometry_representation"] == "cst"
    assert foil.metadata()["cst_contour_rmse_y_over_c"] == 0
    assert foil.metadata()["source_cst_fit_rmse_y_over_c"] > 0


def test_grouping_unites_parent_and_near_duplicates_independent_of_name():
    contour = naca4_coordinates("0012")
    shifted = contour.copy()
    shifted[:, 1] += 0.0002
    distinct = naca4_coordinates("4412")
    rows = [{"airfoil_id": "arbitrary_alias"}, {"airfoil_id": "other_alias"},
            {"airfoil_id": "child", "parent_airfoil_id": "arbitrary_alias"},
            {"airfoil_id": "unrelated"}]
    mapping, report = geometry_groups(rows, [contour, shifted, distinct, naca4_coordinates("0018")])
    assert mapping["arbitrary_alias"] == mapping["other_alias"] == mapping["child"]
    assert mapping["unrelated"] != mapping["child"]
    assert report["parent_links"] == 1
    reverse, _ = geometry_groups(rows[::-1], [naca4_coordinates("0018"), distinct, shifted, contour])
    assert reverse == mapping


def test_augmentation_is_seeded_and_parent_groups_do_not_leak(catalog_config):
    catalog_config["airfoils"]["augmentation"] = {
        "count_per_parent": 1, "fraction_of_parents": 1, "weight_sigma": 0.005,
    }
    first = prepare_airfoils(catalog_config)
    before = first.read_bytes()
    assert len(pd.read_csv(first)) == 6
    prepare_airfoils(catalog_config)
    assert first.read_bytes() == before
    manifest = generate_manifest(catalog_config)
    cases = pd.read_csv(manifest)
    index = pd.read_csv(first)
    for row in index[index.parent_airfoil_id.notna()].itertuples():
        parent_split = cases.loc[cases.airfoil_id == row.parent_airfoil_id, "split"].unique()
        child_split = cases.loc[cases.airfoil_id == row.airfoil_id, "split"].unique()
        np.testing.assert_array_equal(parent_split, child_split)
    cases.loc[0, "status"] = "completed"
    cases.to_csv(manifest, index=False)
    generate_manifest(catalog_config)
    assert pd.read_csv(manifest).iloc[0]["status"] == "completed"
    catalog_config["sampling"]["cases_per_airfoil"] = 8
    with pytest.raises(FileExistsError, match="Existing manifest differs"):
        generate_manifest(catalog_config)


def test_file_family_holdout_keeps_augmented_relatives_together(catalog_config):
    options = catalog_config["airfoils"]
    raw = Path(options["input_dir"])
    raw.mkdir()
    options["family_groups"] = {"first.dat": "001", "second.dat": "001"}
    options["augmentation"] = {"count_per_parent": 1, "fraction_of_parents": 1, "weight_sigma": .005}
    for name, code in zip(options["family_groups"], ("0015", "4415"), strict=True):
        write_dat(raw / name, "NACA" + code, naca4_coordinates(code))
    prepare_airfoils(catalog_config)
    cases = pd.read_csv(generate_manifest(catalog_config), dtype={"family_group": str})
    family = cases[cases.family_group == "001"]
    assert family.airfoil_id.nunique() == 4
    assert family.geometry_group.nunique() == family.split.nunique() == 1
    options["family_groups"]["absent.dat"] = "001"
    with pytest.raises(ValueError, match="known coordinate files"):
        prepare_airfoils(catalog_config)


def test_fixed_atmosphere_reynolds_mach_coupling(catalog_config):
    sampling = catalog_config["sampling"]
    sampling["reynolds"] = [2e5, 1e6]
    sampling["mach"] = [0.02, 0.16]
    sampling["thermodynamic_state"].update({"pressure_Pa": 101325, "chord_m": 0.3})
    prepare_airfoils(catalog_config)
    cases = pd.read_csv(generate_manifest(catalog_config))
    np.testing.assert_allclose(cases.pressure_Pa, 101325, atol=1e-8, rtol=0)
    np.testing.assert_allclose(cases.reynolds, cases.density_kg_m3 * cases.velocity_m_s *
                               cases.chord_m / cases.dynamic_viscosity_Pa_s)
    assert cases.mach.between(0.02, 0.16).all()
    assert set(cases.sampling_mode) == {"fixed_atmosphere_re_to_mach"}
    sampling["mach"] = [0.1, 0.16]
    with pytest.raises(ValueError, match="full Re interval"):
        generate_manifest(catalog_config)


def test_one_bad_pinned_source_stops_the_entire_design(tmp_path, catalog_config):
    source = Path(catalog_config["airfoils"]["input_dir"])
    source.mkdir()
    entries = []
    for code in ("0012", "2412"):
        path = source / f"{code}.dat"
        write_dat(path, code, naca4_coordinates(code))
        entries.append({"source_file": path.name, "source_sha256": sha256_file(path)})
    manifest = source / "import_manifest.json"
    manifest.write_text(json.dumps({"source": {"kind": "fixture"}, "selected": entries}))
    catalog_config["airfoils"].update(naca_codes=[], expected_pinned_sources=2,
                                      import_manifest_sha256=sha256_file(manifest))
    with path.open("a") as stream:
        stream.write("\n")
    with pytest.raises(RuntimeError, match="hash differs"):
        prepare_airfoils(catalog_config)
    assert not (Path(catalog_config["project"]["root"]) / "manifests/airfoils.csv").exists()
    manifest.write_text(manifest.read_text() + "\n")
    with pytest.raises(ValueError, match="manifest hash differs"):
        prepare_airfoils(catalog_config)
    manifest.unlink()
    with pytest.raises(FileNotFoundError, match="Required pinned"):
        prepare_airfoils(catalog_config)


def test_expected_catalog_size_is_enforced(catalog_config):
    catalog_config["airfoils"]["expected_geometries"] = 4
    with pytest.raises(RuntimeError, match="Expected 4 geometries"):
        prepare_airfoils(catalog_config)
