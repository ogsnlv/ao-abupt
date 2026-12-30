# Running the CFD campaign and training

Use this guide for numerical validation and full experiments. To inspect an
existing result or render cases on a laptop, start with the
[quick start](../README.md#quick-start).

## Installation and preflight

The pinned setup targets Ubuntu 24.04 on x86-64 with Python 3.12 and
**OpenCFD OpenFOAM v2512**. Use a local checkout with a path free of spaces.
The full training configuration requests an NVIDIA GPU with a compatible
driver. The software tests have a [CPU installation](../CONTRIBUTING.md).

Run all commands from the repository root. On a fresh Ubuntu host, install
Python's virtual environment support, MPI and the FFT runtime if needed.
The following command changes system packages and needs administrator access.

```bash
sudo apt-get install python3.12-venv mpi-default-bin libfftw3-double3
```

Set up the complete research environment in the checkout.

```bash
bash scripts/setup_python.sh
python3 scripts/install_openfoam.py
source scripts/environment.sh
python scripts/00_preflight.py --config config/workflow.uav.yaml
```

The bootstrap reuses `.venv` and installs the
[CUDA 12.4 lock](../requirements.lock.txt), including PyTorch 2.6.0 and
matching PyG extensions. It looks for `python3.12`, accepts a `PYTHON_BIN`
override and can fall back to `uv`. Keep the CPU test environment separate.

The OpenFOAM installer verifies the three OpenCFD package hashes and uses
Ubuntu's configured apt repositories for additional runtime libraries.
It extracts packages under `.tools/` and writes
`.tools/openfoam2512-root/install-provenance.json`. If v2512 is already
installed, skip the installer and set `OPENFOAM_BASHRC` to its `etc/bashrc`
before sourcing `scripts/environment.sh`. Foundation releases require separate
porting and validation.

The environment script selects OpenFOAM, prepends `.venv/bin` and limits
numerical-library threads. `bash scripts/with_environment.sh COMMAND` applies
the same settings to one command. Check for `OpenFOAM: v2512`, four MPI
ranks per case and a successful preflight before running solvers.

## Current pilot

| Quantity | Authoritative workflow |
| --- | --- |
| Reynolds number | 150,000–1,500,000, logarithmic sampling |
| Incidence / inlet turbulence intensity | −4° to 10° / 0.1–0.5%, logarithmic Tu sampling |
| Reference CFD chord / atmosphere | 1.00 m / 101,325 Pa, 288.15 K |
| Turbulence length scale | 0.01 chord = 0.01 m |
| Derived speed / Mach | approximately 2.19–21.91 m/s / 0.00644–0.06439 |
| Planned geometries / cases | 96 screened sources + 24 CST variants / 1,920 |
| Hardware / concurrency | i9-14900K, RTX 4080 SUPER, 64 GB RAM / up to 3 four-rank CFD cases |
| Shared budget / training reserve | 168 hours / final 36 hours |

At fixed atmosphere, `rho = p/(RT)`, `U = Re mu(T)/(rho c)` and
`Ma = U/sqrt(gamma RT)`. The Mach interval `[0.005, 0.08]` guards this derived
value. The 1 m chord is a CFD reference scale: map a physical UAV section by its
Reynolds number and dimensionless conditions, rather than copying its dimensional
speed. The [research plan](RESEARCH_PLAN.md) retains the 0.30 m physical
mission example and its conversion to the current reference scale.

The 178,080-cell mesh has 168 forward and 180 aft surface cells on each side,
288 wake cells with grading 20, and 140 wall-normal layers. The coarse E387
study reduces surface and wake counts to 70% while retaining the 140 layers.
The fine study increases all counts to 140% of the standard grid. Wall spacing
follows the maximum Re of 1,500,000. Preflight estimates the widest wake cell relative
to the wall spacing on every study grid. The validation driver then runs the
actual OpenFOAM mesh checks on **all** grids before starting any solver. The
per-study measurements are saved in `mesh_screen.json`. Subsequent runs verify
the grid files against the hashes in `mesh_parameters.json`.

With `solver.case_timeout_seconds: null` or the setting absent, a production
solve can run until convergence, 48,000 iterations or the shared CFD deadline.
An explicit positive number sets a timeout in seconds for custom workflows.
Validation separately allows 7,200 seconds per solver run and 14,400 seconds
on meshes refined by 1.4 in both directions. All runs use the same residual
checks and iteration ceiling.

The configuration pins the import manifest, 96 coordinate files and 120 final
geometries. Missing, modified or unlisted inputs stop preparation. The old
`mesh.upstream_cells` and workflow `ab_upt` settings were unused and are rejected.
The leading-edge surface counts set upstream resolution. The training YAML
alone controls model sampling, including 256 volume anchors and 1,024 queries.

The screened CST reconstruction is the actual CFD and model geometry; source-fit
error and original hashes remain recorded. Parents, augmented children and
near-duplicate contours stay in one split. The prepared manifest has 96 groups
(72 train, 13 validation, 11 test), with 1,408 / 288 / 224 planned cases. Accepted
counts can differ; screening does not establish aerodynamic suitability.

## Run validation alone

Use the validation driver to check the pilot without launching a campaign.

```bash
bash scripts/with_environment.sh python scripts/run_validation.py --jobs 2
```

The default validation directory comes from `campaign.validation_gate`. Add
`--prepare-only` to render dictionaries without executing OpenFOAM. A preview
preserves an existing gate decision.

## Launch the campaign and training after scientific review

**The integrated command can launch production CFD immediately after it
verifies the eight-case pilot.** It does not enforce the separate operating
range and timing checks in the [validation plan](VALIDATION_PLAN.md).
Review those results and the run budget before using this command.

```bash
bash scripts/with_environment.sh python scripts/run_pipeline.py \
  --config config/workflow.uav.yaml \
  --training-config config/training.uav.yaml \
  --root work/uav_run_c1m_178k_w20_v3 --validation-root work/uav_validation_c1m_178k_w20_v3
```

Without `--root`, the pipeline places its plan and shared deadline beside
the campaign directory. For example, `uav_campaign_c1m_178k_w20_v3` uses
`uav_run_c1m_178k_w20_v3`. A custom campaign name outside the `uav_campaign`
naming convention gets a `_run` suffix. Pass the original explicit root when
resuming an existing run.

The pipeline saves its 168-hour wall-time budget at first launch. An optional
`--deadline-utc` with a time zone can shorten that budget. The pipeline and
campaign each persist the earliest applicable cutoff across restarts. The last
36 hours are reserved for training. The budget does not guarantee completion.

Resume an unchanged run with the same command. `campaign.validation_gate` must
match `--validation-root/validation_gate.json`. A prepared plan is insufficient:
each cached study must match its prescribed name, settings, case, evidence
and NPZ coefficients. The campaign recomputes the decision before admission
and before training. Every study must pass QC and extraction, and the gate must
match the active merged workflow configuration, validation-reference hashes and
`cfd_source_sha256`. Relevant CFD implementation/configuration/reference changes
require new roots and revalidation. Documentation, tests, unrelated configurations
and model-only changes do not invalidate this CFD identity.

Training configuration and `training_source_sha256` are recorded and checked
separately before training. The broader `source_snapshot_sha256` and source
archive preserve reproducibility without controlling CFD gate validity. Plans
and gates with the old ambiguous identity schema are explicitly rejected: use
new pipeline, campaign and validation roots, update their configuration paths,
and revalidate; keep old roots as evidence.

SIGTERM/SIGINT and deadlines stop owned processes; interrupted CFD cases are
requeued. A stopped or expired training stage records `training_pending`.
Checkpoint resume uses completed epoch boundaries and requires adjacent `best.pt`,
matching mathematical configuration, training implementation and dataset identity.
Do not remove `.campaign.lock` or `.pipeline.lock`: their persistent files are
protected by kernel `flock`, which releases ownership when the process exits.

For recovery, inspect the status, stage logs and case QC before rerunning. Failed
validation withholds the campaign; failed extraction/data integrity, acceptance
rate or minimum-data gates withhold training. Keep rejected-case evidence and
repair the cause without relaxing criteria after observing results. A changed
experiment needs new roots; an unchanged interrupted experiment can resume
within its saved budget. Training uses the configured device and fails if it is
unavailable.

## Acceptance, outputs and scientific limits

The solver is steady incompressible RANS (`simpleFoam`, `kOmegaSSTLM` transition
model). Mach is passive metadata, with no independent compressibility physics.
Solver family and pressure/shear units must match throughout packing and training.
Case acceptance checks mesh quality, solver completion, residuals, stable force
histories, wall `y+ ≤ 1`, finite outputs, common field/force time and agreement
between surface integration and final OpenFOAM coefficients.

The pilot requires 400 accepted samples, six independent groups per split,
and training observations in at least 90% of the 84 joint Re, incidence and Tu
bins. In at least 48 training, eight validation and six test groups, one shape
must have four distinct accepted conditions. `dataset/coverage.json` reports
the counts and any unmet requirements. These are pilot design choices.

Six consecutive failures or a failure rate above 30% after at least 30 completed
attempts latch a stop in the campaign plan. The manifest retains completion
order so a crash or a later successful job cannot erase the decision. Investigate
and start a fresh campaign root after a failure stop. Interrupted jobs remain
eligible for routine resume within budget. The free-disk reserve is 35 GB.

Accepted sample hashes/status are committed before optional raw-case
pruning; dictionaries, logs, force histories and QC remain, and validation retains
raw fields. Rejected cases are excluded rather than zero-filled. Joint
Re/incidence/Tu coverage distinguishes accepted, failed and unattempted regions.

| Root | Key outputs |
| --- | --- |
| `work/uav_run_c1m_178k_w20_v3/` | `pipeline_plan.json`, `pipeline_status.json`, `validation.log`, `campaign_and_training.log` |
| `work/uav_validation_c1m_178k_w20_v3/` | `study_plan.json`, `validation_gate.json`, per-study `study_result.json` and raw evidence |
| `work/uav_campaign_c1m_178k_w20_v3/` | `campaign_plan.json`, `campaign_status.json`, `source_snapshot.zip`, `manifests/cases.csv`, per-case `qc.json`, `results/*.npz` |
| `work/uav_campaign_c1m_178k_w20_v3/dataset/` | Index, schema, training-only normalization and `coverage.json` |
| `work/uav_campaign_c1m_178k_w20_v3/training/ab_upt_4080/` | `best.pt`, `last.pt`, epoch metrics and completed held-out `test_metrics.json` |
| `work/uav_campaign_c1m_178k_w20_v3/` | `training_execution.json` and `logs/training.log` |

Training uses the pinned 192-wide AB-UPT, BF16, activation checkpointing, batch
one and four-step gradient accumulation, with sampled volume queries. Validation
selects `best.pt`; natural completion produces test metrics. Planned pauses do
not evaluate test. Campaign-scale memory and throughput remain unmeasured. Field
targets, units and incidence conventions are in [DATA_SCHEMA.md](DATA_SCHEMA.md);
model changes and checkpoint rules are in [MODEL_CHANGES.md](../ab_upt/MODEL_CHANGES.md).

The E387/NACA pilot gate uses predeclared engineering tolerances, rather than
experimental uncertainty bounds. Experimental chord 0.3048 m and prescribed
reference conditions stay distinct from the campaign DOE; validation first-cell
sizing follows the campaign maximum Re. The tested E387(E) specimen differs
from nominal geometry, and tunnel turbulence depends on measurement filtering.
A gate pass does not establish accuracy for every geometry, separated flow,
Re above approximately 500,000, or the full mission envelope. Held-out errors
are conditional on CFD acceptance; sparse conditions and grouped geometry splits
do not establish semantic family generalization.

A trained 2D model does not establish mission lift, whole-aircraft endurance or
3D UAV performance. Optimized designs need independent refined CFD and fair
baselines under a frozen mission objective; see [RESEARCH_PLAN.md](RESEARCH_PLAN.md).
Historical numerical configurations and diagnostic settings are retained in
[TEST_REPORT.md](TEST_REPORT.md). Preserve active `*_c1m_178k_w20_v3`
roots and scientific receipts before considering archival of old workspaces.

## Compare models and optimize at target lift

[The experiment guide](EXPERIMENTS.md) covers the coefficient-only model,
volume and coefficient loss ablations, multi-seed comparisons, NeuralFoil,
and independent checks of held-out lift curves and finalists. The optimizer
solves incidence separately at the required lift for each phase and Tu. It
reports both nominal and worst-Tu section energy and rejects infeasible designs.
A prediction remains a candidate until independent CFD verification.
