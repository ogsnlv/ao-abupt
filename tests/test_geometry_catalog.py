import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from aerofoam_upt.airfoil import prepare_airfoil, write_dat
from aerofoam_upt.config import load_config
from aerofoam_upt.cst import coordinates_from_cst
from aerofoam_upt.doe import generate_manifest
from aerofoam_upt.geometry_catalog import geometry_groups, import_database
from aerofoam_upt.naca import naca4_coordinates
from aerofoam_upt.prepare import prepare_airfoils


@pytest.fixture
def catalog_config(tmp_path: Path):
    template = Path(__file__).resolve().parents[1] / "config" / "workflow.example.yaml"
    cfg = yaml.safe_load(template.read_text())
    cfg["project"]["root"] = str(tmp_path / "work")
    cfg["airfoils"]["input_dir"] = str(tmp_path / "raw")
    cfg["airfoils"]["naca_codes"] = ["0012", "2412", "4412"]
    cfg["sampling"]["cases_per_airfoil"] = 4
    cfg["sampling"]["thermodynamic_state"]["pressure_bounds_Pa"] = [100, 2e6]
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return load_config(path)


def test_database_import_screens_hashes_and_selects_reproducibly(tmp_path, catalog_config):
    source = tmp_path / "database"
    source.mkdir()
    for code in ["0012", "2412", "4412"]:
        write_dat(source / f"naca{code}.dat", code, naca4_coordinates(code))
    (source / "broken.dat").write_text("broken\n0 nan\n1 0\n")
    first = import_database(catalog_config, tmp_path / "first", database_dir=source,
                            source_version="fixture-v1", limit=2, seed=91)
    second = import_database(catalog_config, tmp_path / "second", database_dir=source,
                             source_version="fixture-v1", limit=2, seed=91)
    report = json.loads(first.read_text())
    assert report == json.loads(second.read_text())
    assert report["counts"] == {"source_files": 4, "accepted_unique": 3,
                                "selected": 2, "rejected": 1}
    assert len(report["source"]["inventory_sha256"]) == 64
    with pytest.raises(FileExistsError):
        import_database(catalog_config, tmp_path / "first", database_dir=source,
                        source_version="fixture-v1")


def test_preparation_detects_changed_import_source(tmp_path, catalog_config):
    source = tmp_path / "database"
    source.mkdir()
    write_dat(source / "naca0012.dat", "NACA0012", naca4_coordinates("0012"))
    output = tmp_path / "imported"
    import_database(catalog_config, output, database_dir=source, source_version="fixture")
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
