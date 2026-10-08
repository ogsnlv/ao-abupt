from pathlib import Path

import pytest
import yaml

from aerofoam_upt.config import ConfigError, load_config


@pytest.mark.parametrize("edit, message", [
    (lambda cfg: cfg["solver"].update(family="compressible_steady_rans"), "incompressible_steady_rans"),
    (lambda cfg: cfg["sampling"]["thermodynamic_state"].pop("pressure_Pa"), "pressure_Pa"),
])
def test_only_fixed_atmosphere_incompressible_configs_load(tmp_path, edit, message):
    cfg = yaml.safe_load((Path(__file__).parents[1] / "config/workflow.example.yaml").read_text())
    edit(cfg)
    path = tmp_path / "workflow.yaml"
    path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ConfigError, match=message):
        load_config(path)
