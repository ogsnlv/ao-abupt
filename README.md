# Airfoil geometry → OpenFOAM → conditioned AB-UPT

This project prepares a reproducible 2D airfoil dataset and trains a conditioned
Anchored-Branched Universal Physics Transformer (AB-UPT) to predict surface and
volume flow fields. The first research objective is mission-envelope airfoil
design; full 3D wing, fuselage and tail design is a later project stage.

The implementation includes geometry import and augmentation, grouped splits,
OpenFOAM case generation, numerical and experimental validation gates, resumable
CFD orchestration, and the actual AB-UPT training code. **A passed CFD validation
gate and a model trained on the resulting campaign are still pending.** The
second eight-case validation passed seven cases; NACA 0012 at +4° retained a
nonconvergent numerical cycle. A 154,000-cell diagnostic subsequently passed
the original QC after mesh refinement and an unchanged continuation. It is
excluded from training. The next candidate requires fresh cold-start validation
and additional geometry/mission-state checks. See
[the verification report](docs/TEST_REPORT.md) for observed results and artifacts.

```text
Screened AeroSandbox/UIUC airfoils + seeded CST variants
  → exact CST geometry used by CFD and the model
  → geometry groups and held-out splits
  → fixed-atmosphere operating conditions
  → predeclared CFD validation study
  → accepted OpenFOAM cases → checked point-cloud dataset
  → conditioned AB-UPT training → held-out evaluation
```

## Pilot scope and hardware

[config/workflow.uav.yaml](config/workflow.uav.yaml) retains the 76,000-cell V2
pilot profile and its failed gate. The
[154,000-cell candidate](work/uav_candidate_154k_domain_pair/workflow.yaml) keeps
the same physical envelope and acceptance limits, with separate V4 work roots.
Its optional ninth validation case provides a matched leading-edge grid for
the enlarged-domain comparison. Preparation is not acceptance. The other
`config/workflow.*.yaml` files are recorded solver experiments. Most are short
overrides: `base: <file>` names a parent config (relative to the child) that is
deep-merged underneath, and gates hash the merged result.

| Quantity | UAV pilot |
| --- | --- |
| Reynolds number | 200,000–1,000,000, logarithmic sampling |
| Incidence | −4° to 10° |
| Chord | 0.30 m |
| Atmosphere | 101,325 Pa, 288.15 K |
| Turbulence intensity | 0.1–0.5%, logarithmic sampling |
| Turbulent length scale | 0.01 chord |
| Derived speed / Mach | approximately 9.7–48.7 m/s / 0.029–0.143 |
| Planned geometries | 96 screened database sources + 24 CST variants |
| Planned cases | 16 conditions × 120 geometries = 1,920 |
| CPU concurrency | Up to 3 simultaneous cases, 4 MPI ranks per case |
| Total pipeline deadline | 168 hours, including validation, CFD and training |
| Training reserve | Final 36 hours reserved for device availability and training |

These settings target an i9-14900K, RTX 4080 SUPER and 64 GB RAM. The deadline
limits execution; it does not guarantee all planned cases or training will
finish. The 1,920-case plan is an initial research dataset, not an established
sample requirement for a publishable surrogate.

At fixed atmosphere, Reynolds number determines speed and Mach:

```text
rho = p / (R T)
U   = Re mu(T) / (rho c)
Ma  = U / sqrt(gamma R T)
```

The configured Mach interval `[0.02, 0.16]` is a consistency guard.
`thermodynamic_state.pressure_Pa` is required: the workflow always samples at a
fixed atmosphere, and the sampling mode is recorded.

## Installation

Run commands from the repository root. The pinned bootstrap targets Ubuntu
24.04 x86-64 and **OpenCFD OpenFOAM v2512**.

```bash
bash scripts/setup_python.sh
python3 scripts/install_openfoam.py
source scripts/environment.sh
python scripts/00_preflight.py --config config/workflow.uav.yaml
```

The Python bootstrap installs [requirements.lock.txt](requirements.lock.txt),
including AeroSandbox 4.2.10, PyTorch 2.6.0 with CUDA 12.4, and compatible PyG
extensions. The OpenFOAM installer verifies the pinned package hash and extracts
it under `.tools/openfoam2512-root`; installation provenance is retained there.
It leaves system OpenFOAM installations in place.

`scripts/environment.sh` selects the private v2512 installation, prepends
`.venv/bin`, and limits numerical-library thread counts. `OPENFOAM_BASHRC` may
select another v2512 installation. Foundation releases require a separate port
and validation. For individual commands without modifying the current shell:

```bash
bash scripts/with_environment.sh python scripts/00_preflight.py --config config/workflow.uav.yaml
```

## Geometry and splits

The current `data/uav_airfoils` import is already populated. On a fresh checkout,
create it once with:

```bash
python scripts/import_airfoil_database.py \
  --config config/workflow.uav.yaml --output-dir data/uav_airfoils --limit 96
```

Validation (`--prepare-only`) and the campaign prepare the airfoils and the case
manifest themselves; there is no separate step-by-step command path.

The importer requires a new or empty destination, preserves original coordinates,
and records the database version, file hashes, screening decisions and seed in
`import_manifest.json`. In the prepared import, 2,174 source files were examined,
1,876 accepted as screened unique candidates, and 96 selected. Screening checks
contour validity, thickness, camber and CST fit error; it does not establish
aerodynamic suitability.

The UAV profile uses `airfoils.use_cst_geometry: true`. It fits eight upper and
eight lower CST weights, a leading-edge modification and trailing-edge thickness;
the sharp trailing edge is fixed for this mesh topology. The reconstructed CST
contour is screened again and becomes the actual CFD geometry. Original-file
hashes and source-fit error remain in metadata. The legacy default without this
flag retains the preprocessed source contour, which can differ from its CST fit.

Augmentation makes small seeded CST perturbations for 25% of selected parents.
Children stay with their parents in one split. Explicit provenance groups and
near-duplicate contours are also joined before splitting; the current similarity
threshold is 0.001 chord on a common cosine grid. These are leakage-control
groups, not aerodynamic families inferred from filenames.

The current manifest has 96 groups: 72 train, 13 validation and 11 test. Their
120 geometries yield 1,408 / 288 / 224 planned cases respectively. All operating
points for a geometry stay in its assigned split. Accepted counts can differ
because failed CFD is excluded. See
`work/uav_campaign/manifests/cases_summary.json` and `geometry_groups.json`.

## CFD fidelity and validation

The only solver family is `incompressible_steady_rans`: steady RANS with
`simpleFoam` and `kOmegaSSTLM` transition modeling (or `kOmegaSST`), with
kinematic gauge pressure and kinematic wall shear (m²/s²). The earlier
compressible `rhoSimpleFoam` path was removed; recover it from git history if a
higher-Mach study needs it. The UAV setup follows the installed OpenCFD
v2512 `simpleFoam/T3A` transition tutorial. Matched numerical diagnostics support
classic SIMPLE, pressure/momentum/turbulence relaxation 0.3, unlimited Gauss linear
gradients, corrected non-orthogonal diffusion, upwind turbulence transport and
absolute linear-solver tolerance 1e-8. The omega equation has `minIter 1` to
prevent skipped updates caused by its small normalized residual. The configurable `gradient_scheme` retains
the legacy cell-limited default for other configurations. The selected cases
in the retained V2 profile have a 48,000-iteration and one-hour cap; its validation
cases have a two-hour cap. The refined candidate retains 48,000 iterations and
uses two-hour production and four-hour validation caps because of the larger
grids. Both inherit the original absolute week deadline.
These are maximum budgets, not guaranteed convergence, and do not relax acceptance.
This is a distinct fidelity requiring its own validated run. The configured
`solver.family` identifies the experiment. Dataset packing
and training reject mixed solver families or inconsistent field units.
For incompressible labels, retained Mach is passive metadata derived from the
fixed-atmosphere Reynolds number; these labels contain no independent
compressibility physics.

All 120 prepared **V2** campaign meshes pass the screening policy after wake
resolution increased from 120 to 200 cells, giving approximately 76,000 cells
per mesh while preserving near-wall spacing. This establishes mesh screening,
not numerical mesh convergence; see `work/uav_campaign/mesh_screening.json`.

`mesh.radial_growth_ratio` is a legacy, unused setting; its value `1.12` does not
control the current mesh. Wall-normal grading is derived from the target first
cell height, domain size and `radial_cells`. The current medium E387 mesh has an
actual cell expansion ratio of approximately `1.13657`; the 154,000-cell
candidate uses approximately `1.09272`. Each geometry's
`mesh_parameters.json` is authoritative for its derived grading. Mesh settings
and acceptance thresholds remain fixed during the current solver comparisons.

Inspect the refined candidate plan without CFD, then run its studies separately
after its source/configuration review:

```bash
python scripts/run_validation.py \
  --config work/uav_candidate_154k_domain_pair/workflow.yaml \
  --root work/uav_validation_v4 --prepare-only
python scripts/run_validation.py \
  --config work/uav_candidate_154k_domain_pair/workflow.yaml \
  --root work/uav_validation_v4 --jobs 3
```

The eight prescribed studies comprise E387 coarse/medium/fine meshes, an enlarged
domain, two experimental conditions, a turbulence sensitivity case, and NACA 0012
at zero and positive incidence. The principal E387 condition is Re 300,289,
alpha 4°; the second is Re 500,094, alpha 4.02°. Validation uses reference chord
0.3048 m and nominal Tu 0.08%, with Tu 0.15% as a sensitivity case. These reference
settings are distinct from the campaign DOE.
The domain study extends radial/wake cell counts and grading to approximately
preserve inner spacing when moving the boundaries. Its rounding and turbulence
decay limitations are recorded in the study plan.
Setting `validation.domain_surface_le_cells: 140` adds a ninth E387 baseline at
the original domain size and uses the same 140-cell leading surface blocks in
the enlarged domain. The paired grids have identical wall coordinates and
tangential spacing. The main medium, coarse, fine and NACA recipes remain
unchanged. Three comparisons must meet the original Cl/Cd/Cm tolerances:
medium to paired baseline, paired baseline to enlarged domain, and medium
directly to enlarged domain. This exposes the wall-grid change and preserves
the original end-to-end bound. Each refined-profile study has at most four
hours of case execution and 15 minutes of meshing; standalone validation must
also be supervised under the shared absolute deadline.

Every study must pass case QC and extraction. Required medium/fine and domain
changes have absolute limits `Cl ≤ 0.01`, `Cd ≤ 0.0005`, `Cm ≤ 0.002`. Reference
limits are absolute `Cl ≤ 0.05` and `Cd ≤ 0.002`; these are engineering pilot
tolerances, not experimental uncertainty bounds. NACA 0012 requires
`|Cl| ≤ 0.005`, `|Cm| ≤ 0.002` at zero incidence and positive lift at +4°.
Coarse-mesh and Tu changes are retained as sensitivity evidence.

Official UIUC E387 Volume 4 numeric polars, original files, report, hashes and
attribution are in [data/reference/uiuc_e387_vol4](data/reference/uiuc_e387_vol4).
The tested E387(E) specimen differs from nominal coordinates, and reported tunnel
turbulence depends on the measurement filter. A passing pilot gate does not
establish accuracy for every geometry, separated flow, Reynolds number above
approximately 500,000, or the full mission envelope.

## Run validation, CFD and training

The integrated command enforces the formal CFD gate before campaign and training.
For this candidate, the additional prospective multi-geometry qualification
must also be completed and reviewed before invoking this entry point:

```bash
bash scripts/with_environment.sh python scripts/run_pipeline.py \
  --config work/uav_candidate_154k_domain_pair/workflow_v5.yaml \
  --training-config work/uav_candidate_154k_domain_pair/training.yaml \
  --root work/uav_run_v5 --validation-root work/uav_validation_v5 \
  --deadline-utc 2026-10-15T00:00:00Z
```

`workflow_v5.yaml` is `workflow.yaml` with only `project.root` and
`campaign.validation_gate` moved to fresh v5 roots. It runs validation and then the campaign in one process, under one deadline,
and launches the campaign only if the validation gate records acceptance for the exact
configuration and source hashes. `campaign.validation_gate` must point to that
same file. A prepared plan alone is insufficient. Source/configuration changes
invalidate the gate and resume identity; use new work roots and revalidate after
intentional experiment changes. Resume an unchanged run with the same command.
The budget is `campaign.maximum_wall_hours` from the first launch, saved in
`pipeline_plan.json`; `--deadline-utc` can only shorten it. The original week
(started 2026-10-01 13:53:46 UTC) ended 2026-10-08 13:53:46 UTC; the deadline
above is an example. SIGTERM/SIGINT or the deadline stops validation studies,
running CFD cases (requeued, not failed) and training.

`campaign.training_reserve_hours: 36` stops new CFD submissions 36 hours before
the shared deadline, leaving that time for device availability and model training.
This reserve is a scheduling limit, not a guarantee that training will finish.

The campaign reuses each geometry mesh, applies mesh/case timeouts, and checks
solver completion, prescribed residuals, force-history stability, wall `y+ ≤ 1`,
field/force time agreement and finite outputs. Surface integration must agree
with final-snapshot OpenFOAM lift, drag and pitching moment. The body-traction
sign is fixed from the OpenFOAM convention; it is never chosen to fit force data.

Rejected cases retain their reasons and are excluded from learning targets.
Training requires at least 100 accepted samples and three independent geometry
groups in each split. The driver enforces failure-rate and consecutive-failure
limits and reserves at least 35 GB free disk space. Accepted samples and hashes
are committed to the manifest before optional raw time directories, processor
outputs and VTK are removed. Logs, force histories, input dictionaries and QC
remain; validation studies retain raw fields. Joint Re/incidence/Tu coverage
reports distinguish accepted, failed and unattempted regions. Held-out metrics
are conditional on CFD acceptance and do not validate unsupported regions.

Training runs on `training.device` from the training config and fails if that
device is unavailable; `training_execution.json` records the command and device.
A deadline or stop records `training_pending`; it does not report successful training. Signals and timeouts
stop processes owned by this pipeline. Checkpoints support training resume at
completed epoch boundaries. To stop a validated campaign after dataset creation:

```bash
python scripts/run_campaign.py --config config/workflow.uav.yaml --dataset-only
```

## Training and artifacts

[config/training.uav.yaml](config/training.uav.yaml) uses the actual pinned AB-UPT
modules, width 192, BF16, activation checkpointing, batch size one and four-step
gradient accumulation. It queries the full surface, 1,024 training volume points
and up to 4,096 evaluation volume points per case. These are initial RTX 4080
SUPER settings; campaign-scale memory use and throughput remain to be measured.
Training allows at most 100 epochs, with validation-based early stopping after
at least 20 epochs and patience 20.

Normalization uses training samples only. Validation chooses `best.pt`; held-out
test metrics are produced at natural completion or the epoch limit. Planned
pauses do not evaluate test. Checkpoints store the model, optimizer, scheduler,
mixed-precision scaler, RNG state, normalization, dataset identity and upstream
version. To inspect data or resume trusted local weights:

```bash
python scripts/train_model.py --config config/training.uav.yaml --validate-only
python scripts/train_model.py --config config/training.uav.yaml \
  --resume work/uav_campaign/training/ab_upt_4080/last.pt
```

Adjacent `best.pt` is required for resume; mathematical configuration and dataset
identity must match. See [ab_upt/MODEL_CHANGES.md](ab_upt/MODEL_CHANGES.md).

| Artifact | Meaning |
| --- | --- |
| `work/uav_run_v2/pipeline_status.json` | Overall stage and failure/stop reason |
| `work/uav_run_v2/pipeline_plan.json` | Frozen provenance and shared deadline |
| `work/uav_run_v2/validation.log` | Validation driver output |
| `work/uav_run_v2/campaign_and_training.log` | Campaign driver output |
| `work/uav_validation_v2/study_plan.json` | Prescribed conditions and criteria |
| `work/uav_validation_v2/validation_gate.json` | Gate decision and supporting results |
| `work/uav_validation_v2/<study>/study_result.json` | Individual study receipt |
| `work/uav_campaign/campaign_status.json` | CFD, packing or training stage |
| `work/uav_campaign/training_execution.json` | Training device and command |
| `work/uav_campaign/manifests/cases.csv` | Conditions, progress, rejection reasons and sample hashes |
| `work/uav_campaign/cases/<case_id>/qc.json` | Case acceptance evidence |
| `work/uav_campaign/results/<case_id>.npz` | Accepted point clouds and targets |
| `work/uav_campaign/dataset/` | Index, schema, normalization and coverage |
| `work/uav_campaign/logs/training.log` | Trainer output |
| `work/uav_campaign/training/ab_upt_4080/` | Checkpoints, epoch metrics and final test metrics |

Surface targets are `[Cp, Ctau_x, Ctau_z]`; volume targets are
`[Cp, Ux/Uinf, Uz/Uinf, omega_y c/Uinf]`. Geometry and queries use `(x/c, z/c)`.
The condition vector is `[log10(Re), Ma, sin(alpha), cos(alpha), log10(Tu)]`.
Positive incidence uses velocity `(cos(alpha), +sin(alpha))` and lift direction
`(-sin(alpha), cos(alpha))`. Legacy samples with another convention must be
regenerated. Pressure and shear are normalized according to recorded solver
units before becoming dimensionless targets.

## Research scope and attribution

The immediate deliverable ends at trained-model evaluation. The differentiable
CST layer and optimization example support later work, but a paper needs a
defined mission objective, geometric constraints, competing surrogate/optimizer
baselines, held-out generalization and independent CFD verification of optimized
designs. The current validation study cannot establish those results. Full 3D UAV
design requires new geometry parameterization, meshing, labels, validation and
aerodynamic objectives; a trained 2D model does not provide that automatically.
The proposed hypothesis, fixed-lift mission objective, baselines and primary
literature are recorded in [the research plan](docs/RESEARCH_PLAN.md).

Workflow code retains [GPLv3](LICENSE) and [NOTICE](NOTICE). Vendored AB-UPT
modules come from [Emmi AI's upstream repository](https://github.com/Emmi-AI/anchored-branched-universal-physics-transformers),
commit `2211068fd58600c52ed38de692f020e2d2b7c987`; original hashes are in
[PROVENANCE.json](ab_upt/_vendor/PROVENANCE.json). Those modules, their derivatives
and model outputs are subject to the separate
[Emmi AI Non-Production License](ab_upt/_vendor/LICENSE), with its retained
[Notice](ab_upt/_vendor/Notice). This is research use in a non-production
environment; the vendor license does not grant unrestricted production use.
Geometry and experimental attribution remain with their source manifests and
[UIUC attribution](data/reference/uiuc_e387_vol4/ATTRIBUTION.txt).
