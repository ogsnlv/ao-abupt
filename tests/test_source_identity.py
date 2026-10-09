"""Exercise source changes against saved validation, without executing CFD."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
import yaml

from aerofoam_upt import campaign, validation


@pytest.fixture
def source_checkout(tmp_path, monkeypatch):
    original = Path(campaign.__file__).resolve().parents[2]
    checkout = tmp_path / "checkout"
    for directory in ("src", "scripts", "ab_upt", "config", "tests"):
        shutil.copytree(original / directory, checkout / directory,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for name in ("pyproject.toml", "requirements.lock.txt", "README.md", "LICENSE", "NOTICE"):
        shutil.copyfile(original / name, checkout / name)
    monkeypatch.setattr(campaign, "__file__", str(checkout / "src/aerofoam_upt/campaign.py"))
    return checkout


def test_saved_cfd_validation_survives_unrelated_source_changes(source_checkout, tmp_path):
    config = source_checkout / "config/workflow.uav.yaml"
    root = tmp_path / "validation"
    plan, _ = validation.prepare_validation(config, root)
    cfd_identity = plan["cfd_source_sha256"]
    training_identity = campaign._training_source_hashes()
    snapshot_identity = campaign._source_snapshot_hashes()
    for name in ("README.md", "tests/test_campaign.py", "config/unrelated_experiment.yaml",
                 "config/training.uav.yaml", "ab_upt/model_2d_conditioned.py",
                 "ab_upt/training.py", "scripts/train_model.py"):
        path = source_checkout / name
        with path.open("a") as stream:
            stream.write("\n# unrelated to CFD\n")
        replay, _ = validation.prepare_validation(config, root)
        assert replay["study_signature"] == plan["study_signature"], name
        assert replay["cfd_source_sha256"] == cfd_identity, name
    assert campaign._training_source_hashes() != training_identity
    assert campaign._source_snapshot_hashes() != snapshot_identity
    project_metadata = source_checkout / "pyproject.toml"
    project_metadata.write_text(project_metadata.read_text() + "\n# tooling/metadata edit\n")
    lock = source_checkout / "requirements.lock.txt"
    lock.write_text(lock.read_text().replace("torch==2.6.0+cu124", "torch==2.7.0"))
    replay, _ = validation.prepare_validation(config, root)
    assert replay["study_signature"] == plan["study_signature"]


@pytest.mark.parametrize("name", ["src/aerofoam_upt/mesh.py", "src/aerofoam_upt/qc.py",
                                 "src/aerofoam_upt/validation.py", "scripts/environment.sh",
                                 "requirements.lock.txt"])
def test_cfd_implementation_change_rejects_saved_validation(source_checkout, tmp_path, name):
    config = source_checkout / "config/workflow.uav.yaml"
    root = tmp_path / "validation"
    validation.prepare_validation(config, root)
    path = source_checkout / name
    if name == "requirements.lock.txt":
        path.write_text(path.read_text().replace("numpy==2.5.3", "numpy==2.6.0"))
    else:
        with path.open("a") as stream:
            stream.write("\n# changed CFD implementation\n")
    with pytest.raises(ValueError, match="use a new validation root"):
        validation.prepare_validation(config, root)


def test_training_identity_ignores_documentation_tests_and_unrelated_configs(source_checkout):
    identity = campaign._training_source_hashes()
    for name in ("README.md", "tests/test_training.py", "config/unrelated_experiment.yaml"):
        with (source_checkout / name).open("a") as stream:
            stream.write("\n# unrelated to training implementation\n")
    assert campaign._training_source_hashes() == identity


def test_active_merged_config_change_rejects_saved_validation(source_checkout, tmp_path):
    parent = source_checkout / "config/workflow.uav.yaml"
    child = source_checkout / "config/active_override.yaml"
    child.write_text("base: workflow.uav.yaml\n")
    root = tmp_path / "validation"
    validation.prepare_validation(child, root)
    cfg = yaml.safe_load(parent.read_text())
    cfg["solver"]["max_iterations"] += 1
    parent.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match="use a new validation root"):
        validation.prepare_validation(child, root)


def test_reference_change_rejects_saved_validation(source_checkout, tmp_path, monkeypatch):
    config = source_checkout / "config/workflow.uav.yaml"
    root = tmp_path / "validation"
    validation.prepare_validation(config, root)
    original = validation._reference_inputs

    def changed_reference(directory):
        rows, hashes = original(directory)
        hashes["e387_clean.csv"] = "changed-reference"
        return rows, hashes

    monkeypatch.setattr(validation, "_reference_inputs", changed_reference)
    with pytest.raises(ValueError, match="use a new validation root"):
        validation.prepare_validation(config, root)


def test_legacy_validation_plan_is_explicitly_rejected(tmp_path):
    root = tmp_path / "validation"
    root.mkdir()
    receipt = root / "study_plan.json"
    receipt.write_text(json.dumps({"study_signature": "old", "source_sha256": {}}))
    before = receipt.read_bytes()
    config = Path(validation.__file__).resolve().parents[2] / "config/workflow.uav.yaml"
    with pytest.raises(ValueError, match="Unsupported validation plan schema.*revalidate"):
        validation.prepare_validation(config, root)
    assert receipt.read_bytes() == before
