"""Interruption and resume contracts; no OpenFOAM executable is used."""
from __future__ import annotations

import hashlib
import json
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

from aerofoam_upt import campaign, runner
from aerofoam_upt.config import ensure_project_dirs
from aerofoam_upt.physics import solver_family_metadata


@pytest.fixture
def campaign_fixture(tmp_path, monkeypatch):
    gate = tmp_path / "validation_gate.json"
    gate.write_text(json.dumps({"pilot_accepted": True}))
    config_path = tmp_path / "workflow.yaml"
    config_path.write_text("test configuration bytes\n")
    cfg = {
        "project": {"root": str(tmp_path / "work"), "random_seed": 41},
        "solver": {"case_timeout_seconds": 30, "family": "incompressible_steady_rans",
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
    frame = pd.DataFrame([
        {"case_id": f"case{i}", "airfoil_id": f"airfoil{i}", "geometry_group": f"group{i}",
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
    monkeypatch.setattr(campaign, "_source_hashes", lambda: source_hashes.copy())
    gate.write_text(json.dumps({"pilot_accepted": True,
                              "base_config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
                              "source_sha256": source_hashes.copy()}))

    def render(row, case, _mesh, _cfg):
        case.mkdir(parents=True)
        (case / "case.json").write_text(json.dumps({
            "case_id": row["case_id"], "airfoil_id": row["airfoil_id"],
            "flow_convention": "positive_alpha_positive_z_v1",
            "turbulence_model": _cfg["solver"]["turbulence_model"],
            **solver_family_metadata(_cfg["solver"]["family"]),
        }))
        (case / "0").mkdir()

    run_counts: dict[str, int] = {}

    def solve(case_path, _cfg, *, force):
        case = Path(case_path)
        run_counts[case.name] = run_counts.get(case.name, 0) + 1
        for name in ("100", "VTK", "processor0"):
            (case / name).mkdir(exist_ok=True)
            (case / name / "raw-evidence").write_text("solver field")
        return {"case_dir": str(case), "returncode": 0,
                "qc": {"passed": True, "reasons": [],
                       "cl": {"mean": 0.817}, "cd": {"mean": 0.0105}}}

    def extract(_case, target, _cfg):
        np.savez_compressed(target, qc_passed=np.array(True), fields=np.array([0.8, 0.01]))
        return {"reference_coefficients": {"cl": 0.817, "cd": 0.0105}}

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
    assert not (fixture["paths"]["root"] / ".campaign.lock").exists()
    first_case = interrupted_case[0]
    monkeypatch.setattr(campaign, "_prune_transient_outputs", original_cleanup)
    status = campaign.run_campaign(str(fixture["config_path"]))
    assert status["stage"] == "dataset_ready"
    assert fixture["run_counts"][first_case] == 1
    committed = pd.read_csv(fixture["manifest"])
    assert set(committed.status) == {"extracted"}
    assert all(Path(path).is_file() for path in committed.result_path)
    # Provenance drift must not be mistaken for an unchanged-source resume.
    fixture["source_hashes"]["source.py"] = "changed-source"
    with pytest.raises(RuntimeError, match="Source.*changed"):
        campaign.run_campaign(str(fixture["config_path"]))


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


def test_stop_request_while_waiting_for_gpu_never_launches_training(campaign_fixture, monkeypatch):
    fixture = campaign_fixture
    training_config = fixture["config_path"].parent / "training.yaml"
    training_config.write_text(json.dumps({"dataset_dir": str(fixture["paths"]["dataset"]),
                                          "output_dir": str(fixture["paths"]["root"] / "training")}))

    def busy_and_stop(**_kwargs):
        handler = signal.getsignal(signal.SIGTERM)
        assert callable(handler)
        handler(signal.SIGTERM, None)
        return True

    def unexpected_training(*_args, **_kwargs):
        pytest.fail("A stop request in the GPU queue launched a training subprocess")

    monkeypatch.setattr(campaign, "_gpu_busy", busy_and_stop)
    monkeypatch.setattr(campaign.subprocess, "Popen", unexpected_training)
    previous_handler = signal.getsignal(signal.SIGTERM)
    status = campaign.run_campaign(str(fixture["config_path"]), str(training_config))
    assert status["stage"] == "training_pending"
    assert signal.getsignal(signal.SIGTERM) == previous_handler
    assert not (fixture["paths"]["root"] / ".campaign.lock").exists()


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

    def gpu_free_in_reserved_window(**_kwargs):
        clock[0] = cfd_deadline + 3600
        return False

    monkeypatch.setattr(campaign, "_gpu_busy", gpu_free_in_reserved_window)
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
    hashes = campaign._source_hashes()
    snapshot_hashes = campaign._snapshot_sources(tmp_path)
    with zipfile.ZipFile(tmp_path / "source_snapshot.zip") as archive:
        assert len(archive.namelist()) == len(set(archive.namelist()))
        for path in fixtures:
            name = str(path.relative_to(project))
            assert archive.read(name) == path.read_bytes()
            assert hashes[name] == snapshot_hashes[name] == hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.parametrize("requested,fallback,busy,actual", [
    ("cpu", False, None, "cpu"), ("cuda", True, True, "cpu"), ("cuda", False, False, "cuda"),
])
def test_training_command_respects_selected_device_and_records_provenance(
    campaign_fixture, monkeypatch, requested, fallback, busy, actual,
):
    fixture = campaign_fixture
    fixture["config"]["campaign"].update(cpu_threads=4, cpu_fallback=fallback)
    if fallback:
        fixture["config"]["campaign"]["gpu_wait_timeout_seconds"] = 2
    training_config = fixture["config_path"].parent / "training.yaml"
    training_config.write_text(json.dumps({"dataset_dir": str(fixture["paths"]["dataset"]),
        "output_dir": str(fixture["paths"]["root"] / "training"), "training": {"device": requested}}))
    clock = [1000.]
    monkeypatch.setattr(campaign.time, "time", lambda: clock[0])
    monkeypatch.setattr(campaign.time, "sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds))
    queries = []

    def query(**kwargs):
        assert requested != "cpu", "Explicit CPU training must never query GPU processes"
        queries.append(kwargs)
        return busy

    monkeypatch.setattr(campaign, "_gpu_busy", query)
    launches = []

    class CompleteTraining:
        pid = 900000
        returncode = 0

        def poll(self):
            return self.returncode

    monkeypatch.setattr(campaign.subprocess, "Popen", lambda command, **kwargs: launches.append((command, kwargs)) or CompleteTraining())
    status = campaign.run_campaign(str(fixture["config_path"]), str(training_config))
    assert status["stage"] == "complete"
    assert status["requested_device"] == requested
    assert status["actual_device"] == actual
    command, kwargs = launches[0]
    if actual == "cpu":
        assert command[command.index("--device") + 1] == "cpu"
        assert {key: kwargs["env"][key] for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")} == {
            "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4"}
        assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == ""
    else:
        assert "--device" not in command
    receipt = json.loads((fixture["paths"]["root"] / "training_execution.json").read_text())
    assert receipt["identity"]["training_sha256"] == hashlib.sha256(training_config.read_bytes()).hexdigest()
    assert receipt["identity"]["source_sha256"] == fixture["source_hashes"]
    assert receipt["fallback_reason"] == ("gpu_wait_timeout" if fallback else None)
    assert receipt["stage"] == "complete"
    assert clock[0] == (1002. if fallback else 1000.)


def test_gpu_query_timeout_is_bounded_and_cannot_authorize_cuda(tmp_path, monkeypatch):
    clock = [1000.]
    monkeypatch.setattr(campaign.time, "time", lambda: clock[0])
    monkeypatch.setattr(campaign.time, "sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds))
    timeouts = []

    def timed_out(command, **kwargs):
        assert json.loads((tmp_path / "execution.json").read_text())["gpu_wait_started_epoch"] == 1000.
        timeouts.append(kwargs["timeout"])
        clock[0] += kwargs["timeout"]
        raise subprocess.TimeoutExpired(command, kwargs["timeout"])

    monkeypatch.setattr(campaign.subprocess, "run", timed_out)
    result = campaign._training_device({}, {"cpu_fallback": True, "gpu_wait_timeout_seconds": 3},
                                       2000., lambda: False, lambda *_args, **_kwargs: None,
                                       tmp_path / "execution.json", {})
    assert timeouts == [3.]
    assert result["actual_device"] == "cpu"
    assert result["fallback_reason"] == "gpu_wait_timeout"
    assert "TimeoutExpired" in result["gpu_query_error"]


def test_resumed_gpu_queue_keeps_first_wait_deadline(tmp_path, monkeypatch):
    clock = [1000.]
    monkeypatch.setattr(campaign.time, "time", lambda: clock[0])
    monkeypatch.setattr(campaign.time, "sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds))
    monkeypatch.setattr(campaign, "_gpu_busy", lambda **kwargs: True)
    options = {"cpu_fallback": True, "gpu_wait_timeout_seconds": 5}
    path = tmp_path / "execution.json"
    first = campaign._training_device({}, options, 2000., lambda: clock[0] >= 1002.,
                                     lambda *_args, **_kwargs: None, path, {"source": "same"})
    assert first["stage"] == "training_pending"
    assert first["actual_device"] is None
    clock[0] = 1004.
    second = campaign._training_device({}, options, 2000., lambda: False,
                                      lambda *_args, **_kwargs: None, path, {"source": "same"})
    assert clock[0] == 1005.
    assert second["actual_device"] == "cpu"
    assert second["gpu_wait_started_epoch"] == 1000.
    monkeypatch.setattr(campaign, "_gpu_busy", lambda **kwargs: pytest.fail("retained CPU fallback must bypass GPU query"))
    third = campaign._training_device({}, options, 2000., lambda: False,
                                     lambda *_args, **_kwargs: None, path, {"source": "same"})
    assert third["actual_device"] == "cpu"
    with pytest.raises(RuntimeError, match="provenance changed"):
        campaign._training_device({}, options, 2000., lambda: False,
                                  lambda *_args, **_kwargs: None, path, {"source": "changed"})


@pytest.mark.parametrize("policy", [{}, {"cpu_fallback": False, "gpu_wait_timeout_seconds": 10},
                                    {"cpu_fallback": True, "gpu_wait_timeout_seconds": 10}])
def test_overall_deadline_prevents_training_even_if_cpu_fallback_enabled(tmp_path, monkeypatch, policy):
    clock = [1000.]
    monkeypatch.setattr(campaign.time, "time", lambda: clock[0])
    monkeypatch.setattr(campaign.time, "sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds))
    monkeypatch.setattr(campaign, "_gpu_busy", lambda **kwargs: True)
    result = campaign._training_device({}, policy,
                                       1002., lambda: False, lambda *_args, **_kwargs: None,
                                       tmp_path / "execution.json", {})
    assert clock[0] == 1002.
    assert result["stage"] == "training_pending"
    assert result["actual_device"] is None
    assert result["stop_reason"] == "stop_requested_or_budget_expired"


@pytest.mark.parametrize("duration", [float("nan"), float("inf"), -1.])
def test_invalid_gpu_wait_policy_is_rejected(tmp_path, duration):
    with pytest.raises(ValueError, match="finite and nonnegative"):
        campaign._training_device({}, {"gpu_wait_timeout_seconds": duration}, 2000., lambda: False,
                                  lambda *_args, **_kwargs: None, tmp_path / "execution.json", {})


def test_stop_kills_running_solvers_and_requeues_the_case(campaign_fixture, monkeypatch):
    fixture = campaign_fixture
    killed = []

    def stopped_solve(case_path, _cfg, *, force):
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
