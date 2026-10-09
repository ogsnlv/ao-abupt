# Airfoil geometry → OpenFOAM → conditioned AB-UPT

This project prepares a reproducible 2D airfoil dataset and trains a conditioned
Anchored-Branched Universal Physics Transformer (AB-UPT) on surface and volume
flow fields. **CFD validation and campaign-model training for the current
envelope are pending.** Historical diagnostics do not qualify it; observed
results and retained evidence are in [TEST_REPORT.md](docs/TEST_REPORT.md).

The supported configurations are [config/workflow.uav.yaml](config/workflow.uav.yaml)
and [config/training.uav.yaml](config/training.uav.yaml). The small workflow under
`tests/fixtures/` is for software tests. The operational path is:

```text
Screened source airfoils + seeded CST variants → grouped geometry splits
  → fixed-atmosphere DOE → formal CFD validation → QC-accepted cases
  → verified point-cloud dataset → conditioned AB-UPT → held-out evaluation
```

## Installation and preflight

Run from the repository root. The pinned bootstrap targets Ubuntu 24.04 x86-64
and **OpenCFD OpenFOAM v2512**:

```bash
bash scripts/setup_python.sh
python3 scripts/install_openfoam.py
source scripts/environment.sh
python scripts/00_preflight.py --config config/workflow.uav.yaml
```

The bootstrap installs [requirements.lock.txt](requirements.lock.txt), including
PyTorch 2.6.0/CUDA 12.4 and compatible PyG extensions. The OpenFOAM installer
verifies the package hash and retains installation provenance under
`.tools/openfoam2512-root`. `scripts/environment.sh` selects that installation,
prepends `.venv/bin`, and limits numerical-library threads. `OPENFOAM_BASHRC` may
select another v2512 installation; Foundation releases require a separate port
and validation. `scripts/with_environment.sh` applies the same environment to a
single command without changing the current shell.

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
speed. The [research plan](docs/RESEARCH_PLAN.md) retains the 0.30 m physical
mission example and its conversion to the current reference scale.

The current workflow retains the approximately 76,000-cell mesh recipe, with
wall spacing recalculated for maximum Re 1,500,000. Actual wall-normal grading
comes from target first-cell height, domain dimensions and `radial_cells`;
each geometry's `mesh_parameters.json` records the derived values. Mesh
screening and numerical convergence for this revised envelope remain required.

Source-file hashes are checked against `data/uav_airfoils/import_manifest.json`.
The screened CST reconstruction is the actual CFD and model geometry; source-fit
error and original hashes remain recorded. Parents, augmented children and
near-duplicate contours stay in one split. The prepared manifest has 96 groups
(72 train, 13 validation, 11 test), with 1,408 / 288 / 224 planned cases. Accepted
counts can differ; screening does not establish aerodynamic suitability.

## Run validation, CFD and training

The integrated command enforces formal validation before campaign and training.
The revised envelope also needs prospective multi-geometry qualification and
review, as described in [VALIDATION_PLAN.md](docs/VALIDATION_PLAN.md); the driver
does not supply that broader qualification automatically.

```bash
bash scripts/with_environment.sh python scripts/run_pipeline.py \
  --config config/workflow.uav.yaml \
  --training-config config/training.uav.yaml \
  --root work/uav_run_c1m --validation-root work/uav_validation_c1m \
  --deadline-utc 2026-10-15T00:00:00Z
```

The absolute deadline above is an example. The 168-hour budget begins at the
first launch and is saved in `pipeline_plan.json`; `--deadline-utc` can only
shorten it. The final 36 hours stop new CFD submissions and reserve time for
device availability and training. Neither limit guarantees completion.

Resume an unchanged run with the same command. `campaign.validation_gate` must
match `--validation-root/validation_gate.json`. A prepared plan is insufficient:
every required validation study must pass QC and extraction, and the gate must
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

Training requires at least 100 accepted samples and three independent geometry
groups in each split. Failure-rate limits and a 35 GB free-disk reserve remain
enforced. Accepted sample hashes/status are committed before optional raw-case
pruning; dictionaries, logs, force histories and QC remain, and validation retains
raw fields. Rejected cases are excluded rather than zero-filled. Joint
Re/incidence/Tu coverage distinguishes accepted, failed and unattempted regions.

| Root | Key outputs |
| --- | --- |
| `work/uav_run_c1m/` | `pipeline_plan.json`, `pipeline_status.json`, `validation.log`, `campaign_and_training.log` |
| `work/uav_validation_c1m/` | `study_plan.json`, `validation_gate.json`, per-study `study_result.json` and raw evidence |
| `work/uav_campaign_c1m/` | `campaign_plan.json`, `campaign_status.json`, `source_snapshot.zip`, `manifests/cases.csv`, per-case `qc.json`, `results/*.npz` |
| `work/uav_campaign_c1m/dataset/` | Index, schema, training-only normalization and `coverage.json` |
| `work/uav_campaign_c1m/training/ab_upt_4080/` | `best.pt`, `last.pt`, epoch metrics and completed held-out `test_metrics.json` |
| `work/uav_campaign_c1m/` | `training_execution.json` and `logs/training.log` |

Training uses the pinned 192-wide AB-UPT, BF16, activation checkpointing, batch
one and four-step gradient accumulation, with sampled volume queries. Validation
selects `best.pt`; natural completion produces test metrics. Planned pauses do
not evaluate test. Campaign-scale memory and throughput remain unmeasured. Field
targets, units and incidence conventions are in [DATA_SCHEMA.md](docs/DATA_SCHEMA.md);
model changes and checkpoint rules are in [MODEL_CHANGES.md](ab_upt/MODEL_CHANGES.md).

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
baselines under a frozen mission objective; see [RESEARCH_PLAN.md](docs/RESEARCH_PLAN.md).
Historical numerical configurations and diagnostic settings are retained in
Git history and [TEST_REPORT.md](docs/TEST_REPORT.md). Preserve active `*_c1m`
roots and scientific receipts before considering archival of old workspaces.

## Attribution

Workflow code retains [GPLv3](LICENSE) and [NOTICE](NOTICE). Vendored AB-UPT comes
from [Emmi AI](https://github.com/Emmi-AI/anchored-branched-universal-physics-transformers),
commit `2211068fd58600c52ed38de692f020e2d2b7c987`; hashes are in
[PROVENANCE.json](ab_upt/_vendor/PROVENANCE.json). Those modules, derivatives and
model outputs have the separate [Emmi AI Non-Production License](ab_upt/_vendor/LICENSE)
and [Notice](ab_upt/_vendor/Notice): research use in a non-production environment,
without an unrestricted production-use grant. Geometry and reference attribution
remain in their manifests and [UIUC attribution](data/reference/uiuc_e387_vol4/ATTRIBUTION.txt).
