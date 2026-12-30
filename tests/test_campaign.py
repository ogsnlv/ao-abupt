"""Interruption and resume contracts; no OpenFOAM executable is used."""
from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import signal
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ao_abupt import campaign, runner
from ao_abupt.config import config_sha256, ensure_project_dirs
from ao_abupt.dataset import CONDITION_COLUMNS, IDENTITY_COLUMNS
from ao_abupt.geometry_catalog import geometry_digest
from ao_abupt.physics import solver_family_metadata


@pytest.fixture
def campaign_fixture(tmp_path, monkeypatch):
    gate = tmp_path / "validation_gate.json"
    gate.write_text(json.dumps({"pilot_accepted": True}))
    config_path = tmp_path / "workflow.yaml"
    config_path.write_text("test_configuration: 1\n")
    cfg = {
        "project": {"root": str(tmp_path / "work"), "random_seed": 41},
        "solver": {"case_timeout_seconds": None, "family": "incompressible_steady_rans",
                   "turbulence_model": "kOmegaSSTLM"},
        "mesh": {"timeout_seconds": 30},
        "sampling": {"reynolds": [200000., 1000000.], "alpha_deg": [-4., 10.],
                     "turbulence_intensity": [.0005, .005]},
        "postprocess": {"store_raw_openfoam_case": False},
        "campaign": {"validation_gate": str(gate), "jobs": 1,
                     "minimum_free_disk_gb": 0, "minimum_samples_for_training": 3,
                     "minimum_geometries_per_split": 1, "maximum_wall_hours": 1},
    }
    paths = ensure_project_dirs(cfg)
    manifest = paths["manifests"] / "cases.csv"
    geometry = np.array([[1., 0.], [.5, .06], [0., 0.], [.5, -.06], [1., 0.]])
    frame = pd.DataFrame([
        {"case_id": f"case{i}", "airfoil_id": f"airfoil{i}", "geometry_group": f"group{i}",
         "geometry_sha256": geometry_digest(geometry),
         "split": split, "status": "planned", "condition_index": 0,
         "reynolds": 300289.0, "mach": 0.07, "alpha_deg": 4.0,
         "turbulence_intensity": 0.0008}
        for i, split in enumerate(("train", "validation", "test"))
    ])
    frame.to_csv(manifest, index=False)
    monkeypatch.setenv("WM_PROJECT_VERSION", "v2512")
    monkeypatch.setattr(campaign, "load_config", lambda _path: cfg)
    monkeypatch.setattr(campaign, "prepare_airfoils", lambda _cfg: None)
    monkeypatch.setattr(campaign, "generate_manifest", lambda _cfg: manifest)
    monkeypatch.setattr(campaign, "build_meshes", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(campaign, "pack_dataset", lambda _cfg: paths["dataset"])
    source_hashes = {"source.py": "stable-fixture-source"}
    monkeypatch.setattr(campaign, "_snapshot_sources", lambda _root: source_hashes.copy())
    monkeypatch.setattr(campaign, "_cfd_source_hashes", lambda: source_hashes.copy())
    monkeypatch.setattr(campaign, "_training_source_hashes", lambda: {"training.py": "stable"})
    monkeypatch.setattr(campaign, "_validation_reference_hashes", lambda: {"reference.csv": "stable"})
    monkeypatch.setattr(campaign, "verify_validation_gate", lambda *_: None)
    gate.write_text(json.dumps({"schema_version": campaign.SOURCE_IDENTITY_SCHEMA_VERSION,
                              "pilot_accepted": True,
                              "base_config_sha256": config_sha256(config_path),
                              "cfd_source_sha256": source_hashes.copy(),
                              "reference_sha256": {"reference.csv": "stable"}}))

    def render(row, case, _mesh, _cfg):
        case.mkdir(parents=True)
        (case / "case.json").write_text(json.dumps({
            **{key: row[key] for key in (*IDENTITY_COLUMNS, *CONDITION_COLUMNS)},
            "flow_convention": "positive_alpha_positive_z_v1",
            "turbulence_model": _cfg["solver"]["turbulence_model"],
            **solver_family_metadata(_cfg["solver"]["family"]),
        }))
        (case / "0").mkdir()

    run_counts: dict[str, int] = {}

    def solve(case_path, _cfg, *, force, deadline):
        case = Path(case_path)
        run_counts[case.name] = run_counts.get(case.name, 0) + 1
        for name in ("100", "VTK", "processor0"):
            (case / name).mkdir(exist_ok=True)
            (case / name / "raw-evidence").write_text("solver field")
        return {"case_dir": str(case), "returncode": 0,
                "qc": {"passed": True, "reasons": [],
                       "cl": {"mean": 0.817}, "cd": {"mean": 0.0105}}}

    def extract(case, target, _cfg):
        row = json.loads((case / "case.json").read_text())
        np.savez_compressed(
            target, **row, qc_passed=True, geometry_xy=geometry, cst_vector=np.zeros(18),
            physical_condition=[row[key] for key in CONDITION_COLUMNS],
            condition=[np.log10(300289.), .07, np.sin(np.deg2rad(4)), np.cos(np.deg2rad(4)), np.log10(.0008)],
            coefficients=[.817, .0105, -.02], surface_xy=geometry, volume_xy=geometry, surface_normal=geometry,
            surface_ds_over_c=np.ones(5), surface_cp=np.zeros(5), surface_ctau=geometry,
            volume_cp=np.zeros(5), volume_velocity=geometry, volume_vorticity=np.zeros(5))
        return {"reference_coefficients": {"cl": .817, "cd": .0105, "cm": -.02},
                "result_sha256": hashlib.sha256(target.read_bytes()).hexdigest()}

    monkeypatch.setattr(campaign, "render_case", render)
    monkeypatch.setattr(campaign, "_run_one", solve)
    monkeypatch.setattr(campaign, "extract_case", extract)
    return {"config": cfg, "config_path": config_path, "paths": paths,
            "manifest": manifest, "run_counts": run_counts, "source_hashes": source_hashes}


def test_accepted_sample_is_durable_before_cleanup_and_resume_does_not_rerun_it(
    campaign_fixture, monkeypatch,
):
    fixture = campaign_fixture
    original_cleanup = campaign._prune_transient_outputs
    interrupted_case = []

    def interrupted_cleanup(case):
        # Observe the public on-disk state at the destructive boundary. A fresh
        # process can recover the accepted sample without reconstructing CFD.
        committed = pd.read_csv(fixture["manifest"])
        receipt = committed.loc[committed.case_id == case.name].iloc[0]
        assert receipt.status == "extracted"
        sample_path = Path(receipt.result_path)
        assert hashlib.sha256(sample_path.read_bytes()).hexdigest() == receipt.result_sha256
        assert (case / "100" / "raw-evidence").exists()
        interrupted_case.append(case.name)
        raise RuntimeError("simulated interruption at cleanup boundary")

    monkeypatch.setattr(campaign, "_prune_transient_outputs", interrupted_cleanup)
    with pytest.raises(RuntimeError, match="simulated interruption"):
        campaign.run_campaign(str(fixture["config_path"]))
    lock = fixture["paths"]["root"] / ".campaign.lock"
    inode = lock.stat().st_ino
    with lock.open("a+") as released:
        fcntl.flock(released, fcntl.LOCK_EX | fcntl.LOCK_NB)
    first_case = interrupted_case[0]
    monkeypatch.setattr(campaign, "_prune_transient_outputs", original_cleanup)
    status = campaign.run_campaign(str(fixture["config_path"]))
    assert status["stage"] == "dataset_ready"
    assert lock.stat().st_ino == inode
    assert fixture["run_counts"][first_case] == 1
    committed = pd.read_csv(fixture["manifest"])
    assert set(committed.status) == {"extracted"}
    assert all(Path(path).is_file() for path in committed.result_path)
    # Provenance drift must not be mistaken for an unchanged-source resume.
    fixture["source_hashes"]["source.py"] = "changed-source"
    with pytest.raises(RuntimeError, match="CFD source.*changed"):
        campaign.run_campaign(str(fixture["config_path"]))


@pytest.mark.parametrize("change", ["configuration", "reference", "legacy_gate"])
def test_campaign_admission_checks_current_validation_inputs(campaign_fixture, monkeypatch, change):
    fixture = campaign_fixture
    monkeypatch.setattr(campaign, "prepare_airfoils", lambda _: pytest.fail("invalid gate admitted CFD"))
    if change == "configuration":
        fixture["config_path"].write_text("test_configuration: 2\n")
        error = "does not match the campaign configuration"
    elif change == "reference":
        monkeypatch.setattr(campaign, "_validation_reference_hashes", lambda: {"reference.csv": "changed"})
        error = "Validation reference inputs changed"
    else:
        path = Path(fixture["config"]["campaign"]["validation_gate"])
        gate = json.loads(path.read_text())
        gate.pop("schema_version")
        path.write_text(json.dumps(gate))
        error = "Unsupported validation gate schema.*revalidate"
    with pytest.raises(RuntimeError, match=error):
        campaign.run_campaign(str(fixture["config_path"]))


def test_legacy_campaign_plan_is_explicitly_rejected(campaign_fixture, monkeypatch):
    fixture = campaign_fixture
    path = fixture["paths"]["root"] / "campaign_plan.json"
    path.write_text(json.dumps({"source_sha256": {}}))
    monkeypatch.setattr(campaign, "prepare_airfoils", lambda _: pytest.fail("legacy plan admitted CFD"))
    with pytest.raises(RuntimeError, match="Unsupported campaign plan schema.*revalidate"):
        campaign.run_campaign(str(fixture["config_path"]))


def test_campaign_lock_excludes_second_launcher_and_keeps_inode(campaign_fixture):
    fixture = campaign_fixture
    lock = fixture["paths"]["root"] / ".campaign.lock"
    with lock.open("a+") as held:
        inode = lock.stat().st_ino
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(RuntimeError, match="Another campaign process owns"):
            campaign.run_campaign(str(fixture["config_path"]))
        assert lock.stat().st_ino == inode
    assert campaign.run_campaign(str(fixture["config_path"]))["stage"] == "dataset_ready"
    assert lock.stat().st_ino == inode


@pytest.mark.parametrize("change", ["implementation", "configuration"])
def test_training_inputs_changed_during_cfd_withhold_training(campaign_fixture, monkeypatch, change):
    fixture = campaign_fixture
    training_config = fixture["config_path"].parent / "training.yaml"
    training_config.write_text(json.dumps({"dataset_dir": str(fixture["paths"]["dataset"]),
                                          "output_dir": str(fixture["paths"]["root"] / "training")}))

    def pack_and_change_training(_cfg):
        if change == "implementation":
            monkeypatch.setattr(campaign, "_training_source_hashes", lambda: {"training.py": "changed"})
        else:
            with training_config.open("a") as stream:
                stream.write("\n# changed training configuration\n")
        return fixture["paths"]["dataset"]

    monkeypatch.setattr(campaign, "pack_dataset", pack_and_change_training)
    monkeypatch.setattr(campaign.subprocess, "Popen", lambda *_a, **_k: pytest.fail("changed training launched"))
    with pytest.raises(RuntimeError, match="Training source/configuration changed while CFD was running"):
        campaign.run_campaign(str(fixture["config_path"]), str(training_config))


def test_coverage_bins_saved_before_cfd_and_failure_report_survives_training_gate(
    campaign_fixture, monkeypatch,
):
    fixture = campaign_fixture
    observed_plans = []

    def failed_case(row, _cfg, _deadline, _retain):
        plan = json.loads((fixture["paths"]["root"] / "campaign_plan.json").read_text())
        observed_plans.append(plan["coverage_binning"])
        initial = json.loads((fixture["paths"]["dataset"] / "coverage.json").read_text())
        assert initial["joint_condition_coverage"]["binning"] == plan["coverage_binning"]
        return {"case_dir": str(fixture["paths"]["cases"] / row["case_id"]),
                "returncode": 1, "qc": {"passed": False, "reasons": ["controlled failure"]}}

    monkeypatch.setattr(campaign, "_case_job", failed_case)
    with pytest.raises(RuntimeError, match="Only 0 accepted samples"):
        campaign.run_campaign(str(fixture["config_path"]))
    assert len(observed_plans) == 3
    report = json.loads((fixture["paths"]["dataset"] / "coverage.json").read_text())
    assert report["counts"]["case_counts"]["failed"] == 3
    assert report["counts"]["case_counts"]["accepted"] == 0
    assert report["accepted_ranges"]["alpha_deg"] is None
    assert len(report["joint_condition_coverage"]["unsupported_planned_bins"]) == 1
    assert report["joint_condition_coverage"]["binning"] == observed_plans[0]


@pytest.mark.parametrize(("serialized_qc", "field"), [
    (np.array(False), np.array([1.0])),
    (np.array("False"), np.array([1.0])),
    (np.array([True, True]), np.array([1.0])),
    (np.array(True), np.array([np.nan])),
])
def test_extraction_cannot_accept_invalid_qc_or_nonfinite_samples(
    campaign_fixture, monkeypatch, serialized_qc, field,
):
    fixture = campaign_fixture

    def invalid_extract(_case, target, _cfg):
        np.savez_compressed(target, qc_passed=serialized_qc, fields=field)
        return {"reference_coefficients": {"cl": 0.817, "cd": 0.0105}}

    monkeypatch.setattr(campaign, "extract_case", invalid_extract)
    row = pd.read_csv(fixture["manifest"]).iloc[0].to_dict()
    result = campaign._case_job(row, fixture["config"], time.time() + 60, retain_raw=False)
    assert "extraction_error" in result
    assert "extraction" not in result
    assert not result.get("prune_raw", False)
    assert (fixture["paths"]["cases"] / row["case_id"] / "100" / "raw-evidence").exists()


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("solver", [{}, {"case_timeout_seconds": None}])
def test_uncapped_case_waits_without_a_fallback_timeout(tmp_path, monkeypatch, stream, solver):
    script = tmp_path / "Allrun"
    script.write_text("#!/bin/sh\necho completed\n")
    script.chmod(0o755)
    waits = []
    wait = subprocess.Popen.wait

    def observe_wait(process, timeout=None):
        waits.append(timeout)
        return wait(process, timeout=timeout)

    monkeypatch.setattr(subprocess.Popen, "wait", observe_wait)
    monkeypatch.setattr(runner, "evaluate_case", lambda *_: {"passed": True, "reasons": []})
    result = runner._run_one(str(tmp_path), {"solver": solver}, force=False, stream=stream)
    assert waits == [None]
    assert result["qc"]["passed"]
    assert (tmp_path / "workflow.stdout.log").read_text() == "completed\n"
    assert not (tmp_path / ".running").exists()


@pytest.mark.parametrize(("case_limit", "budget", "expected"), [
    (None, math.inf, None),
    (None, 12_600, 12_600),
    (None, 0.25, 0.25),
    (7200, math.inf, 7200),
    (7200, 12_600, 7200),
    (7200, 90, 90),
])
def test_case_job_uses_actual_remaining_budget_without_changing_config(
    campaign_fixture, monkeypatch, case_limit, budget, expected,
):
    cfg = campaign_fixture["config"]
    cfg["solver"]["case_timeout_seconds"] = case_limit
    row = pd.read_csv(campaign_fixture["manifest"]).iloc[0].to_dict()
    clock = [1_000.]
    waits = []
    render = campaign.render_case

    def prepare(*args):
        render(*args)
        clock[0] += 10

    class Solver:
        pid = 999999

        def wait(self, timeout=None):
            waits.append(timeout)
            return 0

        def poll(self):
            return 0

    monkeypatch.setattr(runner.time, "time", lambda: clock[0])
    monkeypatch.setattr(campaign, "render_case", prepare)
    monkeypatch.setattr(campaign, "_run_one", runner._run_one)
    monkeypatch.setattr(runner.subprocess, "Popen", lambda *args, **kwargs: Solver())
    monkeypatch.setattr(runner, "evaluate_case", lambda *_: {"passed": True, "reasons": []})
    result = campaign._case_job(row, cfg, deadline=clock[0] + 10 + budget, retain_raw=True)
    assert waits == [expected]
    assert result["qc"]["passed"] and "extraction" in result
    assert cfg["solver"]["case_timeout_seconds"] == case_limit


def test_expired_campaign_budget_skips_launch_and_preserves_evidence(tmp_path, monkeypatch):
    previous = tmp_path / "log.simpleFoam"
    previous.write_text("unfinished")
    monkeypatch.setattr(runner.subprocess, "Popen", lambda *_a, **_k: pytest.fail("launched"))
    result = runner._run_one(str(tmp_path), {"solver": {}}, force=True, deadline=time.time() - 1)
    assert result["skipped"] and result["returncode"] == 124
    assert result["qc"]["reasons"] == ["cfd_wall_time_budget"]
    assert previous.read_text() == "unfinished"
    assert not (tmp_path / ".running").exists()


def test_solver_exit_124_does_not_imply_a_timeout(tmp_path, monkeypatch):
    script = tmp_path / "Allrun"
    script.write_text("#!/bin/sh\nexit 124\n")
    script.chmod(0o755)
    monkeypatch.setattr(runner, "evaluate_case", lambda *_: {"passed": True, "reasons": []})
    result = runner._run_one(str(tmp_path), {"solver": {}}, force=False, deadline=time.time() + 60)
    assert result["returncode"] == 124
    assert not result["qc"]["passed"]
    assert result["qc"]["reasons"] == ["workflow_nonzero_exit"]


def test_campaign_budget_requeues_uncapped_solver_without_a_failure(campaign_fixture, monkeypatch):
    fixture = campaign_fixture
    render = campaign.render_case

    def prepare(row, case, mesh, cfg):
        render(row, case, mesh, cfg)
        script = case / "Allrun"
        script.write_text("#!/bin/sh\nexec sleep 15\n")
        script.chmod(0o755)

    def run_with_short_budget(case_path, cfg, *, force, deadline):
        assert cfg["solver"]["case_timeout_seconds"] is None
        return runner._run_one(case_path, cfg, force, deadline=min(deadline, time.time() + 0.2))

    monkeypatch.setattr(campaign, "render_case", prepare)
    monkeypatch.setattr(campaign, "_run_one", run_with_short_budget)
    monkeypatch.setattr(runner, "evaluate_case", lambda *_: {"passed": False, "reasons": []})
    with pytest.raises(RuntimeError, match="Only 0 accepted samples"):
        campaign.run_campaign(str(fixture["config_path"]))
    frame = pd.read_csv(fixture["manifest"])
    assert frame.status.value_counts().to_dict() == {"planned": 2, "case_created": 1}
    assert frame.completion_order.isna().all()
    status = json.loads((fixture["paths"]["root"] / "campaign_status.json").read_text())
    assert status["stop_reason"] == "cfd_wall_time_budget"
    assert status["active_cases"] == 0
    assert status["counts"] == frame.status.value_counts().to_dict()
    assert status["failed_cases"] == 0
    case = Path(frame.loc[frame.status == "case_created", "case_dir"].item())
    reasons = json.loads((case / "qc.json").read_text())["reasons"]
    assert "cfd_wall_time_budget" in reasons and "case_time_limit" not in reasons
    assert not (case / ".running").exists()


@pytest.mark.skipif(sys.platform != "linux", reason="Uses Linux process-state checks")
def test_case_timeout_stops_its_descendants_and_preserves_unrelated_process(tmp_path, monkeypatch):
    # The owned child deliberately ignores TERM, as an MPI child sometimes can.
    # The unrelated process belongs to a distinct process group and must survive.
    case = tmp_path / "case"
    case.mkdir()
    child_script = (
        "import signal,time; from pathlib import Path; "
        "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        "Path('child.ready').write_text('ready'); time.sleep(60)"
    )
    allrun = case / "Allrun"
    allrun.write_text(
        f"#!{sys.executable}\nimport os,subprocess,sys,time\nfrom pathlib import Path\n"
        "Path('group.pid').write_text(str(os.getpid()))\n"
        f"child=subprocess.Popen([sys.executable, '-c', {child_script!r}])\n"
        "Path('child.pid').write_text(str(child.pid))\nchild.wait()\n"
    )
    allrun.chmod(0o755)
    monkeypatch.setattr(runner, "evaluate_case", lambda *_args: {"passed": False, "reasons": []})
    unrelated = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"],
                                 start_new_session=True)

    def child_alive(pid):
        try:
            return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
        except FileNotFoundError:
            return False

    try:
        result = runner._run_one(str(case), {"solver": {"case_timeout_seconds": 0.5}}, force=False)
        assert (case / "child.ready").exists(), "Owned child did not initialize before timeout"
        child_pid = int((case / "child.pid").read_text())
        end = time.monotonic() + 1
        while child_alive(child_pid) and time.monotonic() < end:
            time.sleep(0.01)
        assert result["returncode"] == 124
        assert "case_time_limit" in result["qc"]["reasons"]
        assert unrelated.poll() is None
        assert not child_alive(child_pid), "Timed-out case left its TERM-ignoring child running"
        assert not (case / ".running").exists()
    finally:
        if (case / "group.pid").exists():
            try:
                os.killpg(int((case / "group.pid").read_text()), signal.SIGKILL)
            except ProcessLookupError:
                pass
        unrelated.terminate()
        unrelated.wait(timeout=5)


def test_external_stop_before_training_never_launches_it(campaign_fixture, monkeypatch):
    fixture = campaign_fixture
    training_config = fixture["config_path"].parent / "training.yaml"
    training_config.write_text(json.dumps({"dataset_dir": str(fixture["paths"]["dataset"]),
                                          "output_dir": str(fixture["paths"]["root"] / "training")}))
    previous_handler = signal.getsignal(signal.SIGTERM)
    stop = []

    def pack_then_stop(_cfg):
        # An embedding driver owns the signals; the campaign must not install its own.
        assert signal.getsignal(signal.SIGTERM) == previous_handler
        stop.append(True)
        return fixture["paths"]["dataset"]

    monkeypatch.setattr(campaign, "pack_dataset", pack_then_stop)
    monkeypatch.setattr(campaign.subprocess, "Popen", lambda *_a, **_k: pytest.fail("stopped campaign launched training"))
    status = campaign.run_campaign(str(fixture["config_path"]), str(training_config), stopped=lambda: bool(stop))
    assert status["stage"] == "training_pending"
    assert (fixture["paths"]["root"] / ".campaign.lock").exists()


@pytest.mark.parametrize("key", ["solver_family", "solver_executable", "pressure_convention", "wall_shear_convention", "turbulence_model"])
def test_existing_case_cannot_reuse_incompatible_fidelity(campaign_fixture, monkeypatch, key):
    fixture = campaign_fixture
    row = pd.read_csv(fixture["manifest"]).iloc[0].to_dict()
    case = fixture["paths"]["cases"] / row["case_id"]
    campaign.render_case(row, case, None, fixture["config"])
    metadata = json.loads((case / "case.json").read_text())
    metadata[key] = "obsolete convention"
    (case / "case.json").write_text(json.dumps(metadata))
    monkeypatch.setattr(campaign, "_run_one", lambda *args, **kwargs: pytest.fail("must reject before solver reuse"))
    with pytest.raises(RuntimeError, match="identity/fidelity mismatch"):
        campaign._case_job(row, fixture["config"], time.time() + 60, retain_raw=True)


def test_training_reserve_shortens_cfd_only_and_training_uses_overall_deadline(
    campaign_fixture, monkeypatch,
):
    import ab_upt.training

    fixture = campaign_fixture
    fixture["config"]["campaign"].update(maximum_wall_hours=168, training_reserve_hours=24)
    training_config = fixture["config_path"].parent / "training.yaml"
    training_config.write_text("test training configuration bytes\n")
    clock = [1000.]
    overall_deadline = clock[0] + 100 * 3600  # parent has already consumed part of the week
    cfd_deadline = overall_deadline - 24 * 3600
    monkeypatch.setattr(campaign.time, "time", lambda: clock[0])
    observed_case_deadlines = []
    original_case_job = campaign._case_job

    def observed_case_job(row, cfg, deadline, retain_raw):
        observed_case_deadlines.append(deadline)
        return original_case_job(row, cfg, deadline, retain_raw)

    monkeypatch.setattr(campaign, "_case_job", observed_case_job)

    def pack_in_reserved_window(_cfg):
        clock[0] = cfd_deadline + 3600
        return fixture["paths"]["dataset"]

    monkeypatch.setattr(campaign, "pack_dataset", pack_in_reserved_window)
    monkeypatch.setattr(ab_upt.training, "load_config", lambda _: {
        "dataset_dir": str(fixture["paths"]["dataset"]),
        "output_dir": str(fixture["paths"]["root"] / "training"),
    })

    class TrainingProcess:
        pid = 900000
        returncode = None

        def poll(self):
            return self.returncode

        def wait(self):
            return self.returncode

    process = TrainingProcess()
    launched_at = []
    terminated_at = []

    def launch(*args, **kwargs):
        launched_at.append(clock[0])
        return process

    def terminate(pid):
        assert pid == process.pid
        terminated_at.append(clock[0])
        process.returncode = -signal.SIGTERM

    monkeypatch.setattr(campaign.subprocess, "Popen", launch)
    monkeypatch.setattr(campaign, "terminate_session", terminate)
    monkeypatch.setattr(campaign.time, "sleep", lambda _: clock.__setitem__(0, overall_deadline + 1))
    status = campaign.run_campaign(str(fixture["config_path"]), str(training_config),
                                   deadline_epoch=overall_deadline)
    assert observed_case_deadlines == [cfd_deadline] * 3
    assert launched_at == [cfd_deadline + 3600]
    assert terminated_at == [overall_deadline + 1]
    assert status["stage"] == "training_pending"
    assert status["stop_reason"] == "stop_requested_or_budget_expired"


def test_source_snapshot_includes_golden_openfoam_dictionaries(tmp_path):
    project = Path(campaign.__file__).resolve().parents[2]
    fixtures = sorted((project / "tests/fixtures").rglob("*"))
    fixtures = [path for path in fixtures if path.is_file()]
    assert any(path.name.startswith("fvSchemes.") for path in fixtures)
    assert any(path.name.startswith("fvSolution.") for path in fixtures)
    hashes = campaign._source_snapshot_hashes()
    snapshot_hashes = campaign._snapshot_sources(tmp_path)
    with zipfile.ZipFile(tmp_path / "source_snapshot.zip") as archive:
        assert len(archive.namelist()) == len(set(archive.namelist()))
        for path in fixtures:
            name = str(path.relative_to(project))
            assert archive.read(name) == path.read_bytes()
            assert hashes[name] == snapshot_hashes[name] == hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_training_launch_records_device_and_provenance(campaign_fixture, monkeypatch, device):
    fixture = campaign_fixture
    training_config = fixture["config_path"].parent / "training.yaml"
    training_config.write_text(json.dumps({"dataset_dir": str(fixture["paths"]["dataset"]),
        "output_dir": str(fixture["paths"]["root"] / "training"), "training": {"device": device}}))
    launches = []

    class CompleteTraining:
        pid = 900000
        returncode = 0

        def poll(self):
            return self.returncode

    monkeypatch.setattr(campaign.subprocess, "Popen", lambda command, **kwargs: launches.append(command) or CompleteTraining())
    status = campaign.run_campaign(str(fixture["config_path"]), str(training_config))
    assert status["stage"] == "complete"
    assert launches[0][-2:] == ["--config", str(training_config)]
    receipt = json.loads((fixture["paths"]["root"] / "training_execution.json").read_text())
    assert receipt["device"] == device
    assert receipt["training_configuration_sha256"] == hashlib.sha256(training_config.read_bytes()).hexdigest()
    assert receipt["training_source_sha256"] == {"training.py": "stable"}
    assert receipt["stage"] == "complete"


def test_stop_kills_running_solvers_and_requeues_the_case(campaign_fixture, monkeypatch):
    fixture = campaign_fixture
    killed = []

    def stopped_solve(case_path, _cfg, *, force, deadline):
        signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
        return {"case_dir": case_path, "returncode": 124, "qc": {"passed": False, "reasons": ["killed"]}}

    monkeypatch.setattr(campaign, "_run_one", stopped_solve)
    monkeypatch.setattr(campaign, "_owned_sessions", lambda: {12345})
    monkeypatch.setattr(campaign, "terminate_session", lambda session, **_kw: killed.append(session))
    status = campaign.run_campaign(str(fixture["config_path"]))
    assert status["stage"] == "stopped"
    assert killed == [12345]
    statuses = set(pd.read_csv(fixture["manifest"]).status)
    assert "failed" not in statuses and "case_created" in statuses


def test_rerun_of_failed_case_archives_stale_logs_without_force(tmp_path, monkeypatch):
    case = tmp_path / "case"
    case.mkdir()
    (case / "log.simpleFoam").write_text("old attempt")
    (case / "qc.json").write_text(json.dumps({"passed": False, "reasons": ["old"]}))
    (case / "Allrun").write_text("#!/bin/sh\necho new > log.simpleFoam\n")
    (case / "Allrun").chmod(0o755)
    monkeypatch.setattr(runner, "evaluate_case", lambda *_args: {"passed": True, "reasons": []})
    runner._run_one(str(case), {"solver": {}}, force=False)
    assert (case / "log.simpleFoam").read_text() == "new\n"
    assert [path.read_text() for path in case.glob("attempts/*/log.simpleFoam")] == ["old attempt"]


def test_failure_stop_survives_an_unchanged_restart(campaign_fixture, monkeypatch):
    f = campaign_fixture
    original = pd.read_csv(f["manifest"])
    frame = pd.concat([original] * 36, ignore_index=True)
    frame["case_id"] = [f"case{i}" for i in frame.index]
    frame.loc[:99, "status"] = "extracted"
    frame.to_csv(f["manifest"], index=False)
    submitted = []

    def failure(row, *_):
        submitted.append(row["case_id"])
        return {"returncode": 1, "qc": {"passed": False, "reasons": ["failure"]}}

    monkeypatch.setattr(campaign, "_case_job", failure)
    path = str(f["config_path"])
    with pytest.raises(RuntimeError, match="acceptance-rate gate"):
        campaign.run_campaign(path)
    assert len(submitted) == 6
    plan = json.loads((f["paths"]["root"] / "campaign_plan.json").read_text())
    assert plan["stop_reason"] == "excessive_case_failures"
    assert plan["failure_stop"] == {"completed": 100, "failures": 6, "consecutive_failures": 6}
    assert (pd.read_csv(f["manifest"]).status == "planned").sum() == 2
    with pytest.raises(RuntimeError, match="acceptance-rate gate"):
        campaign.run_campaign(path)
    assert len(submitted) == 6


def test_failure_replay_retains_streak_across_processes_and_after_drain():
    # Manifest order can differ from completion order with multiple workers.
    frame = pd.DataFrame({"status": ["failed", "extracted", "extraction_failed", "failed"],
                          "completion_order": [3, 4, 2, 1]})
    _, failures, streak, halted = campaign._failure_history(frame[frame.completion_order <= 2].copy(),
                                                            {"stop_after_consecutive_failures": 3})
    assert (failures, streak, halted) == (2, 2, False)
    assert campaign._failure_history(frame, {"stop_after_consecutive_failures": 3}) == (1, 3, 0, True)
    frame.loc[0, "completion_order"] = 4
    with pytest.raises(RuntimeError, match="completion order"):
        campaign._failure_history(frame, {})


def test_campaign_shortening_persists_on_resume(campaign_fixture):
    fixture = campaign_fixture
    path = str(fixture["config_path"])
    deadline = time.time() + 600
    for override in (deadline + 200, deadline, deadline + 500, None):
        assert campaign.run_campaign(path, deadline_epoch=override)["stage"] == "dataset_ready"
    plan = json.loads((fixture["paths"]["root"] / "campaign_plan.json").read_text())
    assert plan["deadline_epoch"] == deadline
    assert max(fixture["run_counts"].values()) == 1
