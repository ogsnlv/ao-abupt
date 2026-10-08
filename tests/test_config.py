from pathlib import Path

import pytest
import yaml

from aerofoam_upt.config import ConfigError, config_sha256, load_config, read_config


@pytest.mark.parametrize("edit, message", [
    (lambda cfg: cfg["solver"].update(family="compressible_steady_rans"), "incompressible_steady_rans"),
    (lambda cfg: cfg["sampling"]["thermodynamic_state"].pop("pressure_Pa"), "pressure_Pa"),
    (lambda cfg: cfg["airfoils"].update(use_cst_geometry=False), "use_cst_geometry"),
    (lambda cfg: cfg["mesh"].update(quality_policy="strict"), "quality_policy"),
])
def test_only_fixed_atmosphere_incompressible_configs_load(tmp_path, edit, message):
    cfg = read_config(Path(__file__).parents[1] / "config/workflow.example.yaml")
    edit(cfg)
    path = tmp_path / "workflow.yaml"
    path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ConfigError, match=message):
        load_config(path)


def test_base_config_is_deep_merged_and_hashed(tmp_path):
    (tmp_path / "base.yaml").write_text("solver: {max_iterations: 10, relaxation_factors: {p: 0.3, U: 0.3}}\n")
    child = tmp_path / "sub" / "child.yaml"
    child.parent.mkdir()
    child.write_text("base: ../base.yaml\nsolver: {relaxation_factors: {U: 0.5}}\n")
    assert read_config(child) == {"solver": {"max_iterations": 10, "relaxation_factors": {"p": 0.3, "U": 0.5}}}
    before = config_sha256(child)
    (tmp_path / "base.yaml").write_text("solver: {max_iterations: 11, relaxation_factors: {p: 0.3, U: 0.3}}\n")
    assert config_sha256(child) != before
