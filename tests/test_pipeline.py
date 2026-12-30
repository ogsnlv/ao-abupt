"""Mock the validation and campaign stages to exercise the driver; never start CFD or training."""
from __future__ import annotations

import fcntl
import importlib.util
import json
import signal
from pathlib import Path

import pytest


@pytest.fixture
def pipeline(tmp_path, monkeypatch):
    path = Path(__file__).resolve().parents[1] / "scripts/run_pipeline.py"
    spec = importlib.util.spec_from_file_location("airfoil_pipeline_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    config = tmp_path / "workflow.yaml"
    training = tmp_path / "training.yaml"
    config.write_text("numerical_settings: 1\n")
    training.write_text("training settings version 1\n")
    validation = tmp_path / "validation"
    cfg = {"project": {"root": str(tmp_path / "campaign")}, "campaign": {
        "maximum_wall_hours": 168, "jobs": 2,
        "validation_gate": str(validation / "validation_gate.json")}}
    calls = {"validation": [], "campaign": []}

    def validate(*args, stopped):
        calls["validation"].append(args)
        return {"pilot_accepted": True}

    def campaign(*args, deadline_epoch, stopped):
        calls["campaign"].append({"args": args, "deadline_epoch": deadline_epoch})
        return {"stage": "complete", "training_output": "model"}

    monkeypatch.setattr(module, "load_config", lambda _: cfg)
    monkeypatch.setattr(module, "_cfd_source_hashes", lambda: {"solver.py": "pinned"})
    monkeypatch.setattr(module, "_training_source_hashes", lambda: {"training.py": "pinned"})
    monkeypatch.setattr(module, "run_validation", validate)
    monkeypatch.setattr(module, "run_campaign", campaign)
    args = ["--config", str(config), "--training-config", str(training),
            "--root", str(tmp_path / "run"), "--validation-root", str(validation)]
    return module, args, cfg, config, tmp_path, calls


def _status(root):
    return json.loads((root / "run/pipeline_status.json").read_text())


def test_success_passes_one_deadline_and_releases_lock(pipeline):
    module, args, _, _, root, calls = pipeline
    assert module.main(args) == 0
    plan = json.loads((root / "run/pipeline_plan.json").read_text())
    assert calls["campaign"][0]["deadline_epoch"] == plan["deadline_epoch"]
    assert _status(root)["stage"] == "complete"
    with (root / "run/.pipeline.lock").open("a+") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)  # released


@pytest.mark.parametrize(("campaign", "run"), [
    ("uav_campaign_c1m_178k", "uav_run_c1m_178k"),
    ("uav_campaign", "uav_run"),
    ("experiment", "experiment_run"),
])
def test_default_run_root_follows_the_configured_campaign(pipeline, campaign, run):
    module, args, cfg, _, root, calls = pipeline
    cfg["project"]["root"] = str(root / campaign)
    assert module.main(args[:4]) == 0
    plan = json.loads((root / run / "pipeline_plan.json").read_text())
    assert plan["provenance"]["campaign_root"] == str(root / campaign)
    assert calls["campaign"][0]["deadline_epoch"] == plan["deadline_epoch"]
    assert module.main(args[:4]) == 0
    assert calls["campaign"][1]["deadline_epoch"] == plan["deadline_epoch"]


def test_false_gate_withholds_campaign(pipeline, monkeypatch):
    module, args, _, _, root, calls = pipeline
    monkeypatch.setattr(module, "run_validation", lambda *_a, stopped: {"pilot_accepted": False})
    with pytest.raises(RuntimeError, match="Validation did not pass"):
        module.main(args)
    assert calls["campaign"] == []
    assert _status(root)["stage"] == "needs_attention"


def test_validation_defaults_to_configured_gate_and_rejects_a_different_root(pipeline):
    module, args, _, _, root, calls = pipeline
    assert module.main(args[:-2]) == 0
    assert calls["validation"][0][1] == str(root / "validation")
    with pytest.raises(RuntimeError, match="inputs changed"):
        module.main([*args[:-1], str(root / "another-validation")])
    assert len(calls["campaign"]) == 1


def test_validation_error_withholds_campaign(pipeline, monkeypatch):
    module, args, _, _, root, calls = pipeline

    def broken(*_args, stopped):
        raise RuntimeError("study crashed")

    monkeypatch.setattr(module, "run_validation", broken)
    with pytest.raises(RuntimeError, match="study crashed"):
        module.main(args)
    assert calls["campaign"] == []
    assert "study crashed" in _status(root)["error"]


@pytest.mark.parametrize("cause", ["deadline", "signal"])
def test_stop_or_deadline_during_validation_withholds_campaign(pipeline, monkeypatch, cause):
    module, args, cfg, _, root, calls = pipeline
    cfg["campaign"]["maximum_wall_hours"] = 1 / 3600
    clock = [0.]
    monkeypatch.setattr(module.time, "time", lambda: clock[0])

    def interrupted(*_args, stopped):
        assert not stopped()
        if cause == "deadline":
            clock[0] = 2.
        else:
            signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
        assert stopped()
        return {"pilot_accepted": False, "status": "stopped"}

    monkeypatch.setattr(module, "run_validation", interrupted)
    assert module.main(args) == 2
    assert calls["campaign"] == []
    assert _status(root)["stage"] == "stopped"


def test_resume_provenance_change_rejected_before_any_stage(pipeline, monkeypatch):
    module, args, _, config, _, _ = pipeline
    assert module.main(args) == 0
    config.write_text("numerical_settings: 2\n")
    monkeypatch.setattr(module, "run_validation", lambda *_a, **_k: pytest.fail("must not run changed inputs"))
    with pytest.raises(RuntimeError, match="Pipeline inputs changed"):
        module.main(args)


def test_legacy_pipeline_plan_rejected_before_any_stage(pipeline):
    module, args, _, _, root, calls = pipeline
    directory = root / "run"
    directory.mkdir()
    (directory / "pipeline_plan.json").write_text(json.dumps({"provenance": {"source_sha256": {}}}))
    with pytest.raises(RuntimeError, match="Unsupported pipeline plan schema.*revalidate"):
        module.main(args)
    assert calls["validation"] == calls["campaign"] == []


def test_second_launcher_is_refused_while_lock_is_held(pipeline):
    module, args, _, _, root, calls = pipeline
    (root / "run").mkdir()
    with (root / "run/.pipeline.lock").open("a+") as held:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(RuntimeError, match="Another pipeline owns"):
            module.main(args)
    assert calls["validation"] == []


def test_deadline_utc_only_shortens_the_budget(pipeline, monkeypatch):
    module, args, _, _, _, calls = pipeline
    monkeypatch.setattr(module.time, "time", lambda: 1_000_000_000.)
    assert module.main(args + ["--deadline-utc", "2001-09-09T02:00:00Z"]) == 0
    assert calls["campaign"][0]["deadline_epoch"] == 1_000_000_800.
    with pytest.raises(ValueError, match="time zone"):
        module.main(args + ["--deadline-utc", "2001-09-09T02:00:00"])


def test_nonfinite_saved_deadline_is_rejected_on_resume(pipeline, monkeypatch):
    module, args, _, _, root, _ = pipeline
    assert module.main(args) == 0
    path = root / "run/pipeline_plan.json"
    plan = json.loads(path.read_text())
    plan["deadline_epoch"] = float("nan")
    path.write_text(json.dumps(plan))
    monkeypatch.setattr(module, "run_validation", lambda *_a, **_k: pytest.fail("invalid saved budget ran"))
    with pytest.raises(ValueError, match="must be finite"):
        module.main(args)


def test_shortened_deadline_survives_omitted_or_later_flag(pipeline, monkeypatch):
    module, args, _, _, root, calls = pipeline
    now = [1_000_000_000.]
    monkeypatch.setattr(module.time, "time", lambda: now[0])
    assert module.main(args) == 0
    assert module.main(args + ["--deadline-utc", "2001-09-09T02:00:00Z"]) == 0
    plan = json.loads((root / "run/pipeline_plan.json").read_text())
    assert plan["deadline_epoch"] == 1_000_000_800.
    now[0] += 801
    assert module.main(args) == 2
    assert module.main(args + ["--deadline-utc", "2001-09-10T02:00:00Z"]) == 2
    assert len(calls["validation"]) == len(calls["campaign"]) == 2
    assert json.loads((root / "run/pipeline_plan.json").read_text()) == plan


def test_bad_deadline_never_creates_a_plan(pipeline):
    module, args, _, _, root, _ = pipeline
    with pytest.raises(ValueError, match="time zone"):
        module.main(args + ["--deadline-utc", "2001-09-09T02:00:00"])
    assert not (root / "run/pipeline_plan.json").exists()
