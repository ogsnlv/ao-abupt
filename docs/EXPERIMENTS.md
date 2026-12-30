# Comparing section designs at prescribed lift

Use the repository root and the [pinned environment](RUNNING.md#installation-and-preflight).
The field and coefficient models require QC-accepted schema-v3 samples. The
standalone NeuralFoil comparison and verification mesh screen can run before
the campaign. A successful software exercise on synthetic data says nothing
about the accuracy of a CFD-trained model.

## Matched controls

Keep the same dataset, split, starts, mission, seed list and verification budget
for every method. Choose methods and seeds before scoring test. To estimate
variation across seeds, use distinct seeds within each model family.

```bash
source scripts/environment.sh
python scripts/train_model.py --config config/training.uav.yaml --validate-only
python -m ab_upt.experiments fit --output work/comparisons \
  --methods coefficient_mlp full no_volume_loss no_coefficient_loss \
  --seeds 2026 2027 2028
python -m ab_upt.experiments score --output work/comparisons \
  --methods coefficient_mlp full no_volume_loss no_coefficient_loss \
  --seeds 2026 2027 2028 --split validation
```

This example requests 12 fits. Start with one method and seed to measure cost.
The integrated campaign trains one AB-UPT. It does not start this comparison.
The comparison fit command scores validation only. After selecting the protocol,
use `--split test` for the final comparison. An unchanged fit can resume after
interruption. AB-UPT resumes at the last committed epoch. The coefficient model
replays epochs following its last validation improvement. Changing the training
implementation, settings or data requires fresh fit directories.

| Method | Inputs and supervision |
| --- | --- |
| `coefficient_mlp` | Three hidden layers of width 96, with normalized CST and condition inputs. Predicts normalized Cl, Cd and Cm directly. AdamW uses a learning rate of 0.001, weight decay 0.0001 and batches of 32. |
| `full` | Conditioned AB-UPT with the five field losses and integrated Cl/Cd loss. |
| `no_volume_loss` | Sets all three volume supervision weights to zero. The volume branch and anchors remain present. |
| `no_coefficient_loss` | Keeps field supervision and sets the direct coefficient loss weight to zero. |

Validation selects each checkpoint. The original AB-UPT training command also
reports its final test metrics on CFD face locations. The separate comparison
command integrates field predictions on the canonical CST segments used by the
optimizer. These two quadratures can give different values. Compare methods
using the same command. Each method writes per-case predictions, case and
group mean absolute errors, worst absolute errors, and errors by condition.
The bootstrap resamples geometry groups 2,000 times with a fixed seed. A single
group has no group interval. Standard deviation across independent seeds and
the fraction of errors within two such deviations are descriptive statistics.

A shape is flagged as unfamiliar when its distance to the nearest training
shape exceeds the training 95th percentile of nearest distances computed with
each shape's own group excluded. Distances use the 18 train-standardized CST
parameters. This warning cannot certify generalization. The pilot split groups
parents and near duplicates. To run a separately planned family holdout, supply
`airfoils.family_groups` as a mapping from coordinate filenames relative to
`input_dir` to curated lineage labels. The group builder joins matching labels
before assigning splits. Use fresh roots and check the resulting group counts.
The default data have no curated family labels.

## Target-lift search

[The mission YAML](../config/mission.uav.yaml) specifies a 0.30 m physical
section at 24.5166 N/m and three speeds. The reference atmosphere gives
`Re = rho V c / mu`. For the 1 m CFD chord the passive Mach feature uses
`V c / (a c_ref)`. The nine states cover three phases and three inlet Tu levels.
For each candidate, the solver scans −4° to 10° for the first increasing lift
crossing, refines a bracket, and checks absolute Cl error ≤ 0.0001 and a local
lift slope of at least 0.01 per degree. A missing crossing is reported as
infeasible. A coarse scan can miss a narrow crossing.

```bash
python -m ab_upt.optimization_example work/comparisons/full/seed-2026/best.pt \
  --member work/comparisons/full/seed-2027/best.pt \
  --member work/comparisons/full/seed-2028/best.pt \
  --mission-config config/mission.uav.yaml --objective robust \
  --steps 40 --output work/designs/full.json
```

Use the `coefficient_mlp` checkpoints under their own method directory to run
the same search on the control. A single trusted local checkpoint also works.
The optimizer reads
`dataset_dir` from `config/training.uav.yaml` by default. Use `--dataset-dir`
for a different verified dataset. The common start defaults to the train-only
mean vector. `--initial-sample`
accepts an NPZ with a CST vector. Keep the start fixed across comparisons.

The optimized quantity is the section profile-energy proxy in J/m. Each phase
contributes duration × dynamic pressure × physical speed × physical chord × Cd.
`robust` uses the largest Cd across Tu **within that phase**. `nominal` uses
Tu = 0.003 and still checks feasibility across the scenarios. The root uses
mean predicted lift. Each member must give positive drag and |Cm| ≤ 0.12.
The score records seed spread, incidence, lift error and moment at each state.

For the active turbulence level in each phase, the derivative at fixed lift is
`dCd/dg = Cd_g - (Cd_alpha / Cl_alpha) Cl_g`. Autograd supplies the shape
partials. A 0.02° local probe estimates the incidence derivatives, clipped to
the angle interval. The search projects onto training bounds, backtracks and
re-solves lift. It retains feasible improvements and re-scores the returned
shape. A local search can stall and has no global optimality guarantee.

Hard constraints include a sharp trailing edge and a positive upper/lower gap.
The gap check tests extrema of the degree-seven shape polynomial. Additional
checks use a 1,025-point grid per side for thickness and camber, the exact
ordinate difference at the spar, a leading-edge radius proxy from each side's
first weight, and curvature over 0.01 ≤ x/c ≤ 0.99. The 6% spar thickness at
0.30 chord, minimum 0.001c nose radius, curvature limit 45/c and moment limit
are configurable pilot assumptions. They do not establish structural safety.

## NeuralFoil control

Use an isolated Python 3.12 environment for the external model. From the repo
root the following commands reproduce the reference comparison, including
Ncrit 9 and separate sensitivity runs at 8 and 10.

```bash
python3.12 -m venv .tools/neuralfoil
.tools/neuralfoil/bin/python -m pip install -r requirements.neuralfoil.txt
PYTHONPATH=src .tools/neuralfoil/bin/python -m ab_upt.neuralfoil_baseline \
  --output work/comparisons/neuralfoil.json
```

Optional `--dataset-dir work/uav_campaign_c1m_178k_w20_v3/dataset --split validation`
scores the same accepted held-out cases. `--design work/designs/full.json`
evaluates a finalist at target lift. NeuralFoil receives the exact CST weights
and uses its own transition parameter. Ncrit does not have a validated mapping
to inlet Tu here. The two E387 experimental points provide a limited reference.

## Independent verification

Use a new directory for each protocol. The default command prepares geometry
and dictionaries. `--screen` builds and checks the meshes without running flow
solvers. `--execute` rechecks the formal gate before any flow solve. It can be
expensive and is separate from the one-week campaign.

```bash
python -m ab_upt.verification --held-out-groups 3 --root work/polar-audit --screen
python -m ab_upt.verification --design work/designs/full.json \
  --design work/designs/coefficient_mlp.json --root work/finalist-audit --screen
```

The first command selects one unaugmented shape per test group in seeded order
without consulting labels. It uses the three mission Reynolds numbers at nominal
Tu. The second checks each matched initial design and finalist at all nine
states. Use distinct filenames and identical starts, dataset, step limit and
learning rate. For nominal designs, pass a mission YAML with `objective: nominal` to
`--mission`. The verification inputs, mesh factors and source digests are
recorded in `verification_plan.json`.

Both protocols run on a 1.4× refined mesh and on an enlarged domain with matched
first spacing. A fixed eight-angle sweep starts each state. At most six further
incidences refine the CFD lift bracket, independently of the surrogate's angle.
This permits up to 84 solves per held-out shape or 252 per mission design,
including its domain checks. An initial design and its finalist count as two
designs. Both meshes use the per-case refined validation cap of 14,400
seconds in the current workflow. Failed solves remain visible and no verification sample enters training. A state needs
successful CFD QC and extraction, target lift, positive drag, acceptable Cm and
the original domain-difference bounds. The last bracket must still meet the
minimum lift slope. The report preserves unresolved states. It credits a paired
energy reduction only when both designs pass every check. Negative reductions
indicate increased drag energy.

After the independent sweep is complete, compare surrogate lift feasibility
and target-lift drag error separately.

```bash
python -m ab_upt.experiments score-polars --output work/comparisons \
  --methods coefficient_mlp full --seeds 2026 2027 2028 \
  --verification-dir work/polar-audit
```

Scoring replays the saved gate, group selection, case receipts, sample checksums
and lift solves. No flow solver runs during scoring. Use `--workflow` to select
the original workflow if the polar study used a custom path.

These checks assess consistency under the same RANS closure. Claims about
external accuracy, a benefit over the baseline or whole-aircraft endurance
require additional evidence.
