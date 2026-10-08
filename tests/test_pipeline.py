"""Mock stage processes to exercise orchestration; never start CFD or training."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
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
    config.write_text("numerical settings version 1\n")
    training.write_text("training settings version 1\n")
    validation = tmp_path / "validation"
    validation.mkdir()
    (validation / "validation_gate.json").write_text(json.dumps({"pilot_accepted": True}))
    campaign = tmp_path / "campaign"
    campaign.mkdir()
    (campaign / "campaign_status.json").write_text(json.dumps({"stage": "complete", "training_output": "model"}))
    cfg = {"project": {"root": str(campaign)}, "campaign": {
        "maximum_wall_hours": 168, "jobs": 2,
        "validation_gate": str(validation / "validation_gate.json")}}
    monkeypatch.setattr(module, "load_config", lambda _: cfg)
    monkeypatch.setattr(module, "_source_hashes", lambda: {"solver.py": "pinned"})
    args = ["--config", str(config), "--training-config", str(training),
            "--root", str(tmp_path / "run"), "--validation-root", str(validation)]
    return module, args, cfg, config, tmp_path


class FakeProcess:
    next_pid = 900000

    def __init__(self, returncode):
        self.returncode = returncode
        self.pid = FakeProcess.next_pid
        FakeProcess.next_pid += 1
        self.signals = []

    def poll(self):
        return self.returncode

    def send_signal(self, signum):
        self.signals.append(signum)
        self.returncode = -signum

    def wait(self):
        assert self.returncode is not None
        return self.returncode


def test_validation_nonzero_withholds_campaign(pipeline, monkeypatch):
    module, args, _, _, root = pipeline
    commands = []

    def popen(command, **kwargs):
        commands.append(command)
        return FakeProcess(2)

    monkeypatch.setattr(module.subprocess, "Popen", popen)
    assert module.main(args) == 2
    assert len(commands) == 1
    assert commands[0][1].endswith("run_validation.py")
    status = json.loads((root / "run/pipeline_status.json").read_text())
    assert status["stage"] == "needs_attention"
    assert status["failed_stage"] == "validation"


def test_false_gate_withholds_campaign_even_on_zero_exit(pipeline, monkeypatch):
    module, args, _, _, root = pipeline
    (root / "validation/validation_gate.json").write_text(json.dumps({"pilot_accepted": False}))
    commands = []

    def popen(command, **kwargs):
        commands.append(command)
        return FakeProcess(0)

    monkeypatch.setattr(module.subprocess, "Popen", popen)
    with pytest.raises(RuntimeError, match="Validation did not pass"):
        module.main(args)
    assert len(commands) == 1


def test_deadline_forwards_term_and_withholds_campaign(pipeline, monkeypatch):
    module, args, cfg, _, root = pipeline
    cfg["campaign"]["maximum_wall_hours"] = 1 / 3600
    clock = [0.]
    monkeypatch.setattr(module.time, "time", lambda: clock[0])
    monkeypatch.setattr(module.time, "sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds))
    process = FakeProcess(None)
    launches = []

    def popen(command, **kwargs):
        launches.append(command)
        return process

    monkeypatch.setattr(module.subprocess, "Popen", popen)
    assert module.main(args) == 2
    assert process.signals == [signal.SIGTERM]
    assert len(launches) == 1
    assert json.loads((root / "run/pipeline_status.json").read_text())["stage"] == "stopped"


def test_resume_provenance_change_rejected_before_subprocess(pipeline, monkeypatch):
    module, args, _, config, root = pipeline
    monkeypatch.setattr(module.subprocess, "Popen", lambda *args, **kwargs: FakeProcess(2))
    assert module.main(args) == 2
    config.write_text("numerical settings version 2\n")
    monkeypatch.setattr(module.subprocess, "Popen", lambda *args, **kwargs: pytest.fail("must not launch changed inputs"))
    with pytest.raises(RuntimeError, match="Pipeline inputs changed"):
        module.main(args)
    assert json.loads((root / "run/.pipeline.lock").read_text())["released"] is True


def test_surviving_child_prevents_second_launcher(pipeline):
    module, args, _, _, root = pipeline
    (root / "run").mkdir()
    (root / "run/.pipeline.lock").write_text(json.dumps({
        "owner_pid": 900000, "owner_start": "nonexistent",
        "child_pid": os.getpid(), "child_start": module._pid_start(os.getpid()),
        "released": False,
    }))
    with pytest.raises(RuntimeError, match="surviving child"):
        module.main(args)


def test_success_uses_same_deadline_and_releases_lock(pipeline, monkeypatch):
    module, args, _, _, root = pipeline
    commands = []

    def popen(command, **kwargs):
        commands.append(command)
        return FakeProcess(0)

    monkeypatch.setattr(module.subprocess, "Popen", popen)
    assert module.main(args) == 0
    assert len(commands) == 2
    campaign_command = commands[1]
    deadline = campaign_command[campaign_command.index("--deadline-epoch") + 1]
    plan = json.loads((root / "run/pipeline_plan.json").read_text())
    assert float(deadline) == plan["deadline_epoch"]
    assert json.loads((root / "run/pipeline_status.json").read_text())["stage"] == "complete"
    assert json.loads((root / "run/.pipeline.lock").read_text())["released"] is True


def test_fresh_revision_inherits_absolute_parent_budget(pipeline, monkeypatch):
    module, args, _, _, root = pipeline
    parent = root / "original_pipeline_plan.json"
    parent.write_text(json.dumps({"started_epoch": 100., "deadline_epoch": 20000.,
                                  "provenance": {"old_source": "allowed to differ in a new revision"}}))
    monkeypatch.setattr(module.time, "time", lambda: 10000.)
    commands = []
    monkeypatch.setattr(module.subprocess, "Popen", lambda command, **_: commands.append(command) or FakeProcess(0))
    assert module.main(args + ["--budget-plan", str(parent)]) == 0
    plan = json.loads((root / "run/pipeline_plan.json").read_text())
    assert plan["started_epoch"] == 100.
    assert plan["run_started_epoch"] == 10000.
    assert plan["deadline_epoch"] == 20000.
    assert plan["budget_parent"] == {"path": str(parent), "started_epoch": 100.,
                                     "deadline_epoch": 20000.,
                                     "sha256": hashlib.sha256(parent.read_bytes()).hexdigest()}
    assert commands[1][commands[1].index("--deadline-epoch") + 1] == "20000.0"


def test_inherited_resume_omits_flag_but_verifies_unchanged_parent(pipeline, monkeypatch):
    module, args, _, _, root = pipeline
    parent = root / "parent.json"
    parent.write_text(json.dumps({"started_epoch": 100., "deadline_epoch": 20000.}))
    monkeypatch.setattr(module.time, "time", lambda: 10000.)
    monkeypatch.setattr(module.subprocess, "Popen", lambda *_args, **_kwargs: FakeProcess(2))
    assert module.main(args + ["--budget-plan", str(parent)]) == 2
    original = (root / "run/pipeline_plan.json").read_bytes()
    monkeypatch.setattr(module.time, "time", lambda: 15000.)
    assert module.main(args) == 2
    assert (root / "run/pipeline_plan.json").read_bytes() == original
    other = root / "different_parent_path.json"
    other.write_bytes(parent.read_bytes())
    with pytest.raises(RuntimeError, match="cannot replace its budget"):
        module.main(args + ["--budget-plan", str(other)])
    parent.write_text(json.dumps({"started_epoch": 100., "deadline_epoch": 30000.}))
    monkeypatch.setattr(module.subprocess, "Popen", lambda *_args, **_kwargs: pytest.fail("must reject changed budget before launch"))
    with pytest.raises(RuntimeError, match="parent changed"):
        module.main(args)


def test_resume_cannot_replace_or_attach_budget_parent(pipeline, monkeypatch):
    module, args, _, _, root = pipeline
    monkeypatch.setattr(module.subprocess, "Popen", lambda *_args, **_kwargs: FakeProcess(2))
    assert module.main(args) == 2
    parent = root / "parent.json"
    parent.write_text(json.dumps({"started_epoch": 100., "deadline_epoch": 20000.}))
    with pytest.raises(RuntimeError, match="cannot replace its budget"):
        module.main(args + ["--budget-plan", str(parent)])


@pytest.mark.parametrize("field", ["started_epoch", "deadline_epoch"])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_parent_budget_never_launches(pipeline, monkeypatch, field, value):
    module, args, _, _, root = pipeline
    parent = root / "parent.json"
    data = {"started_epoch": 100., "deadline_epoch": 20000., field: value}
    parent.write_text(json.dumps(data))
    monkeypatch.setattr(module.subprocess, "Popen", lambda *_args, **_kwargs: pytest.fail("invalid budget launched"))
    with pytest.raises(ValueError, match="must be finite"):
        module.main(args + ["--budget-plan", str(parent)])


def test_expired_inherited_budget_records_stop_without_launch(pipeline, monkeypatch):
    module, args, _, _, root = pipeline
    parent = root / "parent.json"
    parent.write_text(json.dumps({"started_epoch": 100., "deadline_epoch": 20000.}))
    monkeypatch.setattr(module.time, "time", lambda: 20001.)
    monkeypatch.setattr(module.subprocess, "Popen", lambda *_args, **_kwargs: pytest.fail("expired budget launched"))
    assert module.main(args + ["--budget-plan", str(parent)]) == 2
    assert json.loads((root / "run/pipeline_status.json").read_text())["stage"] == "stopped"
    assert json.loads((root / "run/pipeline_plan.json").read_text())["deadline_epoch"] == 20000.


def test_nonfinite_saved_deadline_is_rejected_on_resume(pipeline, monkeypatch):
    module, args, _, _, root = pipeline
    monkeypatch.setattr(module.subprocess, "Popen", lambda *_args, **_kwargs: FakeProcess(2))
    assert module.main(args) == 2
    path = root / "run/pipeline_plan.json"
    plan = json.loads(path.read_text())
    plan["deadline_epoch"] = float("nan")
    path.write_text(json.dumps(plan))
    monkeypatch.setattr(module.subprocess, "Popen", lambda *_args, **_kwargs: pytest.fail("invalid saved budget launched"))
    with pytest.raises(ValueError, match="must be finite"):
        module.main(args)
