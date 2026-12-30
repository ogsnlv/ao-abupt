# Verification report

The [shared results](results/README.md) include the v2 pilot, mesh and timing tables
and one surface example. Raw runs and logs stay in local work directories.
The [artifact index](results/artifact-digests.csv) records original relative paths and
SHA-256 digests for readers with access to those archives. Historical commands,
settings and test counts below describe the revisions in which they ran.

## Campaign status

The v3 workflow removes the one-hour production timeout and the runner's
implicit two-hour fallback. The 48,000-iteration ceiling, validation timeouts,
acceptance criteria and shared 168-hour budget remain in effect. The integrated
workflow reserves the final 36 hours for training. A solve interrupted by the
shared CFD deadline stays pending and does not count as a failed attempt.

On 2026-12-29, two short four-rank OpenFOAM checks verified the timeout
passed to the solver process. One allowed the full 3.5 hours remaining in
the test budget. The other had no deadline. Both ran for just two iterations.
QC rejected both as expected.
Across eight validation cases, 186 of 200 rendered inputs matched v2 byte
for byte. Only directory paths changed in the other 14 metadata files.

The v3 configuration requires its own validation pass. The earlier timing
study leaves open how many cases will converge and how many accepted samples
will fit in the campaign budget. Review throughput before a full launch.

## 178,080-cell pilot with wake grading 20 (v2)

**All eight formal cases passed.** The [decision](results/pilot-v2.csv)
agrees with the independent replay.
The [case results](results/pilot-v2.csv)
include histories and checks of the saved fields. All eight runs started
from uniform fields. NACA 0012 at +4° converged after 12,939 iterations
with Cl 0.464133. Peak y+ across the eight cases was 0.34542.

| Check | Absolute Cl difference | Absolute Cd difference | Absolute Cm difference |
| --- | ---: | ---: | ---: |
| Medium to fine | 0.004476 | 0.0000752 | 0.000699 |
| Medium to enlarged domain | 0.002515 | 0.0003034 | 0.000018 |
| Required grid and domain limits | 0.010000 | 0.0005000 | 0.002000 |
| E387 at Re 300,289 vs. experiment | 0.004873 | 0.0010799 | — |
| E387 at Re 500,094 vs. experiment | 0.001864 | 0.0010714 | — |
| Required experimental limits | 0.050000 | 0.0020000 | — |

Every pairing of the final 300 force records met the required grid and
domain limits. The sensitivity check
also shows a persistent coarse-to-medium moment difference of about 0.00218.
It exceeds the indicative limit of 0.002. The original plan makes this
comparison informational. The two experimental points leave much of the
Reynolds-number range untested.

### One-hour follow-up study

Only one of five standard-grid pilot cases finished within the former
3,600-second production limit. In the
[24-case follow-up](results/timing-v2.csv),
all 24 cold starts reached that limit. The integrated driver checks the
eight formal cases only. No production cases or training on CFD data
were launched.

| 1 m reference chord | Attempted | Accepted | Timeouts |
| --- | ---: | ---: | ---: |
| Loiter, cruise and dash on five training shapes | 15 | 0 | 15 |
| NACA 0012 and E387 controls | 4 | 0 | 4 |
| Additional probes at operating extremes | 5 | 0 | 5 |

The [protocol](VALIDATION_PLAN.md#prospective-checks-for-the-current-grid)
required all 19 mission and control cases to pass. Actual lift and drag
remain unknown. None of the probes supplied a training label.

The [solver histories](results/README.md#timing-study)
contain 120,509 complete SIMPLE iterations. None met every residual limit.
At the last complete step pressure was furthest over its limit in 21 cases
and vertical velocity in three. Twenty cases also exceeded a force-variation
limit. CLARK Y at dash illustrates the risk of accepting stable forces alone.
Its force variation was within tolerance while pressure was 43 times its
limit. No solver reported a fatal error.

The follow-up took 8.00 hours with three concurrent four-rank cases.
Each completed 3,132–8,616 iterations. The five accepted standard-grid
pilot cases needed 10,429–21,448 iterations with up to two concurrent jobs.
The input check
recovered the prescribed flow settings for all 32 cases. The control grids
agreed in normalized x and z to within 1.7 × 10⁻¹³ chord. Inlet turbulence,
reference chord, parallel partitions and computer load can differ. The
host briefly reached 100°C. CPU assignments
changed during the first three cases. The study establishes a timing problem
on this host. It cannot establish divergence or predict time to convergence.

With 36 of 168 hours reserved for training, three workers have at most
396 case-hours. Even a successful case every hour would miss the 400-sample
floor. In the planned order,
434 consecutive successes first satisfy all coverage checks. That requires
an average of at most 54.75 minutes per attempt before setup, validation or
failures. A longer time limit alone cannot close this gap. Measure accepted
cases per hour under controlled concurrency and review the available compute
before committing to the campaign. Preserve the acceptance criteria.

### Reproducibility and surface labels

The validation process received a stop signal after the first two results.
The interrupted logs
were archived. The driver rechecked the completed studies and started the
fine and enlarged cases again from iteration one. The processor assignment
was adjusted during validation after the host reported thermal throttling.
All cases retained four MPI ranks, the same controls and the original clocks.

The first attempt
was stopped after one completed case. The two interrupted cases and the
previously accepted case remain excluded from the replacement study.

The surface audit
found 33 incorrect nose labels on 25 of 134 grids. All 95,002 faces now
agree with the oriented mesh normals. Re-extracting nine saved field sets
changed seven side labels and restored the face order. Every other array
matched exactly after reordering. The maximum change in a double-precision
integral was 1.39 × 10⁻¹⁷. The replacement plan
retains the solver inputs and thresholds.

The selection record
freezes the change after the previous failure. The measurements
show that the first wake cell is now 0.02130 chord wide, down from 0.03460.
The final wake cell grew from 0.346 to 0.426 chord. The wake-to-surface
width ratio at the NACA trailing edge fell from 14.84 to 9.14. All eight
studies retain their surface coordinates, solver, initial fields and limits.
The enlarged grid uses 318 wake cells to preserve the first interval.

The separate cold start
passed NACA 0012 at +4° in 12,946 iterations with Cl 0.464132.
A termination signal interrupted the first attempt at this diagnostic.
The restart comparison
documents the overlap. Neither attempt contributes a formal result.

All 120 campaign grids,
eight validation meshes and
six held-out meshes passed the
unchanged wall-resolved 2D mesh policy. The lowest campaign face interpolation
weight was 0.07557 and peak non-orthogonality was 67.76°. The maximum
estimated wake aspect ratios for the coarse and enlarged E387 grids were
93,957 and 90,023, both below 100,000.

All 260 software tests
passed on the corrected source. The final checks
repeated the tests and verified the OpenFOAM installation, package dependencies,
source hashes and validation decision. An offline wheel build reproduced
all 48 Python files. All 30 top-level modules imported from the unpacked
wheel and reconstructed the nine mission states using the supplied inputs.
The input comparison
found 186 identical files and 14 changes confined to directory names. The
catalog comparison
verified the 1,920 planned conditions and their group assignments.
The GPU checkpoint test
found identical values across 258 model and 762 optimizer tensors after
160 steps with and without interruption. The test used synthetic labels.

### Review findings and regression checks

Run `python -m pytest tests -q` in the project
environment for the software checks. Mesh and flow results are separate.

| Finding | Current behavior | Regression checks |
| --- | --- | --- |
| Wake aspect ratio | Estimates every required grid and checks all eight generated grids before any flow solve. | [Validation](../tests/test_validation.py) |
| Solver completion | Requires the affirmative final convergence message and both in-plane velocity residuals. | [QC](../tests/test_qc.py) |
| Stored results | Recomputes the gate from the prescribed cases, snapshots, original receipts and verified coefficients. | [Evidence replay](../tests/test_validation.py) |
| Input drift | Rejects changed pinned geometry, incorrect catalog size and obsolete settings. | [Catalog](../tests/test_geometry_catalog.py) and [configuration](../tests/test_config.py) |
| Training data | Requires extraction digests, embedded identities and matching operating conditions. Blocks duplicate content and split leakage. | [Packing](../tests/test_dataset_adapter.py), [training](../tests/test_training.py) and [surface extraction](../tests/test_extraction_integrity.py) |
| Restarts | Replays completion order and stop decisions, and keeps the earliest deadline. | [Campaign](../tests/test_campaign.py) and [pipeline](../tests/test_pipeline.py) |
| Sparse operating points | Requires repeated conditions across independent geometry groups and joint training bins. | [Coverage](../tests/test_coverage.py) and [pilot contract](../tests/test_pilot_contract.py) |
| Optimization | Checks geometry, solves for target lift, applies the moment limit and retains the best feasible design after projection. | [Mission](../tests/test_mission.py) and [optimizer inputs](../tests/test_optimization_context.py) |
| Scientific comparisons | Supports coefficient and field controls, held-out angle sweeps, and independent checks of both starting and final designs. | [Experiment tests](../tests/test_experiments.py) and [protocol](EXPERIMENTS.md) |

## 178,080-cell pilot with wake grading 10

**Seven of eight cases passed.** The study
failed because NACA 0012 at +4° exhausted its 7,200-second budget. At the
last complete iteration, 24,372, the initial pressure residual was 228 times
the limit and the largest force variation was 4.85 times its limit. The
decision
agrees with the replay.
All six E387 cases, both experimental comparisons and NACA symmetry passed.
No failed, interrupted or diagnostic case contributes a training sample.

The absolute medium-to-fine changes were 0.009731 in Cl, 0.000134 in Cd and
0.001769 in Cm. The Cl result was close to the 0.01 limit. A separate pair of continuations
used half the six outer residual limits. The lift difference fell to 0.009118
and drag and moment remained within their limits.

An isolated replay saved fields every four iterations. Both pressure components
peaked near x/c = 0.99415 and z/c = −0.00701, just below the trailing edge.
The periods of 33.6 and 39.1 iterations describe numerical updates. The
matched relaxation tests
showed that reducing either pressure or velocity relaxation left the moment
oscillation largely intact.

The selection record
fixes the new resolution and timing budget before solving. At the standard
resolution there are 168 forward and 180 aft cells on each side, 288 wake
cells per side and 140 radial layers. Surface and wake counts increase by 20%.
The fine case has 348,880 cells and a 14,400-second clock. All other validation
cases retained 7,200 seconds. Production then had a 3,600-second cap. No acceptance
threshold, solver scheme or iteration limit changed.

| Grid set | Passed mesh QC | Cells per grid |
| --- | ---: | ---: |
| Campaign | 120 / 120 | 178,080 |
| Formal study | 8 / 8 | 124,880–348,880 |
| Held-out verification | 6 / 6 | 348,880 and 378,684 |

The highest campaign non-orthogonality was 67.76° and the smallest face
interpolation weight was 0.05856. The mesh logs
retain the generic warnings evaluated by the project's wall-resolved 2D policy.
The gate needs accepted flows and coefficient comparisons in addition to these
mesh checks. Production CFD and training remain on hold.

The 251 software tests
passed. The integrated launcher now derives its shared run directory from the
configured campaign. The initial preparation
stopped before flow solves to make this correction. Of the 200 rendered inputs,
186 matched the earlier mesh screen byte for byte. The other 14 differed
only in directory names. The catalog replay
matched all 1,920 case IDs, physical conditions, geometry digests, groups and
splits.

### Checkpoint continuity at the new tensor sizes

A synthetic fixture
used 434 cases, 696 surface queries and 30,000 stored
volume points per case. The test paused after the first epoch, resumed from
the saved checkpoint and completed 160 steps. A second run without interruption
ended with identical values for all 258 model and 762 optimizer tensors. The
random states, learning-rate schedules and both validation losses also matched
on this GPU. The 52 synthetic test samples remained unscored. This checks the
training pipeline independently of CFD prediction quality.

### Coverage under hypothetical rejection patterns

The original schedule first meets the training requirements at 434 successful
cases. Dropping every tenth case requires 444 attempts. Rotating that offset
one place per 120-case round moves the first eligible point to 489 attempts.
In a separate check, removing all cases at 8° and above leaves 1,648 examples
but only 72 of 84 joint bins. The configured 90% threshold correctly blocks
training. These scenarios
assume dispatch-order completion and use no CFD labels.

## Previous 148,400-cell pilot

**The formal study failed.** The decision
agreed with the replay. Seven of eight cases passed. NACA 0012
at +4° passed at iteration 11,854 with Cl 0.461160. Both experimental comparisons,
the domain comparison and symmetry passed. The fine grid exhausted 7,200 seconds
during iteration 16,926. Pressure was 1.563 times the limit at the last
complete step. A separate continuation
converged at 17,847. The absolute differences from medium were 0.010908
in Cl, 0.000141 in Cd and 0.002026 in Cm. Both lift and moment exceeded their
limits. The continued case is excluded from the formal decision.

Surface integration identified pressure as the main
source of the change. The front 30% of the chord accounted for 43% of the
signed change in lift and the aft 30% accounted for 93% of the change in
moment. This motivated refinement of both surface sections and the wake.

The frozen plan
uses the same experimental conditions, solver, residuals, coefficient limits,
48,000-iteration ceiling and 7,200-second validation cap as the first 1 m pilot.
Every solve starts from the uniform fields. None of the earlier results can
count toward this decision.

| Grid set | Passed mesh QC | Cells per grid |
| --- | ---: | ---: |
| Campaign | 120 / 120 | 148,400 |
| Formal study | 8 / 8 | 103,880–290,864 |
| Held-out verification meshes | 6 / 6 | 290,864 and 315,570 |

The archive
contains the logs and parameters for all 134 meshes. The catalog replay
verified all 1,920 case IDs, conditions, geometry digests, groups and splits.
The worst campaign non-orthogonality was 67.66° and the lowest interpolation
weight was 0.05861. The full table
retains the per-grid measurements.

### Why the resolution changed

- The original 84,000-cell family failed NACA 0012 at +4°. Increasing only
  the radial count to 140 left pressure 7.53 times the limit at iteration
  48,000. Refining the surface as well passed the same case in 11,850 iterations.
- At 70% of all revised cell counts, coarse E387 reached the iteration cap
  with pressure 688 times the limit. The predeclared follow-up
  kept its 406 surface cells and 168 wake cells per side and increased the
  radial count from 98 to 140. All wall coordinates matched exactly. The
  largest relative difference in first-layer height
  was below 10⁻¹¹. The new coarse diagnostic passed at iteration 10,486.
- This choice keeps the medium-to-fine comparison at 1.4 times the counts in
  both directions. Only surface and wake counts change between coarse and
  medium. A single refinement ratio cannot describe all three grids.

### Software and data integrity

242 tests passed.
Validation previews and missing OpenFOAM environments preserve prior decisions.
The standalone and integrated commands derive the validation directory from
the configured gate. Ruff passed for first-party source, scripts and tests.
Eleven import findings remain in the unchanged vendored model code.
The GPU and
analytic
exercises reproduced the software checks described below on synthetic data.

The full-size fixture
initially exposed a loader failure
on string case IDs. The training-only fix
accepts those IDs. All 1,920 campaign cases reproduced their original sampling
at epochs 0, 1 and 99 in a separate check.
The frozen CFD sources, workflow and study plan did not change.

The repeat exercise
packed 434 generated samples and checked every file and the training moments.
Each had 481 contour points, 580 surface queries and 30,000 volume points.
AB-UPT used 317 training and 65 validation samples. The remaining 52 were
excluded from scoring. The RTX 4080 SUPER completed one epoch, then resumed
from the saved checkpoint for a second epoch. The log
records 160 optimizer steps and a finite, nonzero design gradient after reload.
Synthetic geometries and labels cannot establish aerodynamic performance.

### Nominal target-lift screen

The NeuralFoil exercise
used only the 88 planned training shapes. Two failed the leading-edge constraint.
Of the other 86, nine first failed the moment bound and one first failed the
dash lift requirement. The same 76 shapes in 62 groups passed at Ncrit 8, 9
and 10. Ncrit 9 predicted nominal angles of 2.116°, −0.117° and −1.597° for
the planned training mean in loiter, cruise and dash. The accepted training
mean will depend on CFD outcomes. This check leaves all 1,920 planned states
unchanged. Ncrit has no calibrated mapping to the CFD inlet turbulence.

## Wake mesh and integrity checks — 2026-12-25

**The 84,000-cell pilot failed formal validation.** Seven of eight cases passed.
The gate
and the independent replay
agree. The campaign rejected the failed gate in an admission check. No production
CFD cases or campaign models were started.

The first pilot used the 1 m reference chord, Re 150,000–1,500,000 and a
240-cell wake with overall grading 10. The original wake used 200 cells and
grading 20. The grid study uses the original benchmark chord and acceptance
criteria. The numerical runs use OpenCFD OpenFOAM v2512 with four MPI ranks
per case. Their frozen study plan
records the settings, input digests and tolerances.

### Mesh and catalog

| Grid set | Passed the project mesh policy | Cells per grid |
| --- | ---: | ---: |
| Campaign geometries | 120 of 120 | 84,000 |
| Required validation studies | 8 of 8 | 41,160–164,640 |
| Three independent test groups, two grids each | 6 of 6 | 164,640 and 181,728 |

Coarse E387 and the enlarged domain now have maximum aspect ratios of
91,733 and 86,474, down from 135,371 and 129,358. The unchanged project
limit is 100,000. The minimum campaign face interpolation weight was 0.05861,
above 0.05. OpenFOAM also emits generic aspect-ratio and determinant warnings.
The mesh archive
preserves these warnings, the actual metrics and mesh digests. See the
full table for each grid.

All 1,920 planned case IDs, airfoil IDs, groups and splits matched the previous
1 m manifest in order. The group counts were 72 training, 13 validation and
11 test. The preflight and cached mesh replay both passed. A two-iteration
solver diagnostic was rejected by QC as intended.

The following coverage scenarios
assume that every scheduled case succeeds. A supported group has at least one
shape with four distinct operating conditions. The calculation uses the
campaign scheduler's interleaved order.

| Scheduled cases | Occupied training bins | Supported groups in train / validation / test | Coverage gate |
| ---: | ---: | ---: | --- |
| 100 | 48 / 84 | 0 / 0 / 0 | Fail |
| 400 | 83 / 84 | 27 / 6 / 6 | Fail |
| 434 | 84 / 84 | 50 / 8 / 8 | Pass |
| 480 | 84 / 84 | 72 / 13 / 11 | Pass |

The schedule calculation
first passes at 434 cases. At 433 only seven validation groups have a shape
with four conditions. The integrated pipeline reserves 36 of 168 hours for
training. With three concurrent jobs, 132 hours allow an average of 54.7
minutes per case for the first 434, or 12.4 minutes for all 1,920. Both
estimates assume continuous utilization and zero overhead. Validation,
meshing, failed runs and idle time reduce the budget available for accepted
cases. Actual completion order can differ from dispatch order.

The planned mean training shape passed the pilot geometry checks. A constructed
shape inside the same coefficient bounds had a minimum gap of −0.21294 chord.
The hard crossing check rejected it.

### CFD evidence

The case report
links the original decisions, force histories and residuals. Both interrupted
attempts were archived after the first validation controller ended. The
medium and fine studies restarted from zero. The rerun comparison
shows that four-rank Scotch decompositions can differ with the same input
files. The maximum differences in Cd across the common iterations were
0.0000511 on medium and 0.0000438 on fine. Only complete runs enter validation.

| E387 grid at Re 300,289 and 4° | Iterations | Cl | Cd | Cm | Peak y+ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Coarse | 42,510 | 0.849297 | 0.011282 | −0.089407 | 0.220 |
| Medium | 28,063 | 0.836574 | 0.011346 | −0.086754 | 0.216 |
| Fine | 12,210 | 0.829527 | 0.011505 | −0.085312 | 0.224 |
| Enlarged domain | 30,542 | 0.838982 | 0.011026 | −0.086751 | 0.218 |
| Tu 0.15% | 12,507 | 0.838107 | 0.011360 | −0.086963 | 0.216 |

The required medium-to-fine changes of 0.007047 in Cl, 0.000159 in Cd and
0.001441 in Cm passed. The medium absolute errors of 0.019574 in Cl and
0.000846 in Cd passed the first E387 experimental check. The informational
coarse-to-medium comparison exceeded the lift and moment tolerances.
The enlarged-domain differences of 0.002408 in Cl, 0.000320 in Cd and
0.0000033 in Cm passed. Raising the inlet turbulence intensity from 0.08%
to 0.15% changed drag by 0.000014 in the informational sensitivity check.

The NACA 0012 symmetry check at Re 500,000 and zero incidence passed at
17,168 iterations. The lift coefficient was 1.03 × 10⁻⁷, the pitching moment
coefficient was 3.36 × 10⁻⁸, and the peak wall y+ was 0.144.

The NACA 0012 +4° case
reached 48,000 iterations. The last pressure and Uz residuals were
1.41 × 10⁻⁵ and 2.78 × 10⁻⁶ against limits of 10⁻⁶ and 2 × 10⁻⁶.
The pitching moment failed the variation and drift checks. Peak y+ was 0.217.
Passing the solver QC checks is a prerequisite for testing the sign of lift.
No coefficient from this failed solve entered the gate or a training sample.

The resolution study
tested two grids with 140 normal layers. Refining both tangential blocks to
140 forward and 150 aft cells per side, with aft grading 2.56, reduced
spacing near x/c = 0.425 from 0.01218 to 0.00644 chord. On that 148,400-cell
mesh the cold NACA diagnostic
passed QC and extraction at iteration 11,850. Cl was 0.461160, Cd was
0.009498 and Cm was −0.001472. This separate run cannot replace the formal case.

The alternative 300-cell wake
with grading 20 passed all eight mesh checks. Its separate coarse flow trial
ended at 48,000 iterations with pressure residual 0.001014 and Uz residual
0.00000919. Both exceeded the original limits. Its wall y+ and force variation
passed. This trial was excluded from the gate and training.

The separate prospective protocol
retains the five additional geometry groups and two controls from the earlier
screen. Extreme Reynolds numbers now match the wider envelope. Seven new
meshes passed, all 24 input dictionaries were verified on reuse, and no case
matched a production geometry and operating state. The GOE 165 dash proposal
remains a boundary check because the external model could not attain target
lift in the prescribed range.

### Software checks and modeling limits

The Python 3.12 suite
passed **231 tests**. Preflight, CLI help, dependency checks, shell syntax and
the whitespace check passed. Ruff reported 16 existing findings across the
repository, down from 23 on the initial working tree. Eleven are in vendored
code. No new lint finding appeared.

An RTX 4080 SUPER ran the full-width AB-UPT, both ablations and the coefficient
control on a small synthetic fixture. Each method produced finite predictions
and nonzero finite design gradients. In a separate analytic fixture with 1,080
examples, three MLP seeds and six optimization steps, the optimizer met all
nine prescribed lift targets within 0.0001 and lowered the predicted test
objective from 79,604 to 76,343 J/m. These are software exercises. They
provide no evidence of a real design improvement or campaign throughput.

The second E387 experimental case passed at 21,687 iterations. Its absolute
errors were 0.015705 in Cl and 0.000837 in Cd. Both comparisons used the
canonical CST airfoil. The isolated NeuralFoil check
reproduced the predictions at Ncrit 9 and recorded Ncrit 8 and 10 separately.

| E387 condition | Measured Cl | RANS Cl | NeuralFoil Cl | Measured Cd | RANS Cd | NeuralFoil Cd |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Re 300,289 at 4° | 0.817 | 0.836574 | 0.821476 | 0.0105 | 0.011346 | 0.009651 |
| Re 500,094 at 4.02° | 0.833 | 0.848705 | 0.823474 | 0.0084 | 0.009237 | 0.007660 |

RANS overpredicted drag on both rows. NeuralFoil underpredicted it on both.
The two points cannot establish model superiority or accuracy above Re 500,094.
The [experiment guide](EXPERIMENTS.md) documents the matched protocols.

## Historical results

The entries below record earlier versions and their original work directories.
Descriptions of active jobs, deadlines and scripts reflect their recorded dates.
The archived local controllers are outside this checkout. For current commands,
use the [run guide](RUNNING.md).

## Reference chord and envelope update — 2026-10-08

The current `config/workflow.uav.yaml` uses a **1 m reference CFD chord** and
**Re 150,000–1,500,000**, logarithmically sampled. At the configured sea-level
atmosphere this gives speed 2.1911–21.9106 m/s and Mach 0.00644–0.06439.
The Mach guard is `[0.005, 0.08]`, and turbulence length remains `0.01c`
(0.01 m). Incidence, turbulence intensity and cases per geometry are unchanged.

A fresh manifest under `work/uav_campaign_c1m` contains 1,920 planned cases,
120 geometries and 96 groups. Checks confirmed the physical Re/speed relation,
fixed pressure, configured condition bounds and identical geometry split
assignments. The original campaign manifest was not changed. See
envelope check.
Training paths now target this new campaign, with a fresh validation gate under
`work/uav_validation_c1m`.

Validation mesh/domain preparation now derives first-cell sizing from the
campaign maximum Re instead of assuming 1,000,000. Experimental reference chord
0.3048 m, prescribed benchmark states and acceptance criteria are preserved.
The campaign's target first-cell height is approximately 6.459 micrometres;
this is an input estimate, not measured wall y+ or a mesh-quality result.

The full CPU software suite passed **146 tests in 26.05 seconds**, including
render-only validation preparation for both the old and new envelopes and
first-cell/domain-spacing checks. **No CFD or model training was launched for
this revision.** A fresh CFD validation and mesh screen remain required; the
earlier numerical results below do not qualify the widened envelope.

## Workflow simplification and retained experiment settings — 2026-10-09

The supported execution path now uses only `config/workflow.uav.yaml` and
`config/training.uav.yaml`; a portable workflow under `tests/fixtures/` serves
software tests. Historical experiment YAMLs were removed after auditing their
callers and retained evidence. They remain in Git history. Generated work roots,
including all case dictionaries, provenance, logs, QC, reports and rejected
results, were preserved. The settings below retain the effective numerical
differences without treating historical experiments as supported entry points.

CFD gate identity is `cfd_source_sha256`; training implementation identity is
`training_source_sha256`. The active merged workflow and validation references
remain separate checked identities. `source_snapshot_sha256` preserves the
broader archival snapshot and does not invalidate CFD acceptance when only
documentation, tests, unrelated configs or model implementation change. Old
ambiguous-identity plans/gates require new roots and revalidation. Campaign and
pipeline lock files persist; descriptor ownership controls their kernel locks.
This revision adds no CFD or model-training result.

CFD source identity includes geometry/DOE/meshing, OpenFOAM rendering/execution,
QC/extraction/packing, validation and driver/environment code. Its dependency
identity covers only pinned CFD runtime packages; training dependencies and
project/tooling metadata cannot invalidate CFD acceptance. Training records its
own implementation and mathematical-configuration identity in schema-3
checkpoints and checks both `last.pt` and `best.pt` before resume. Legacy
checkpoints require a fresh output root and retraining.

Verification: the full `.venv/bin/pytest -q` suite passed **165 tests**, with
32.90 seconds wall time. These include CFD/source/config/reference boundaries,
training-source/configuration rejection before launch and checkpoint resume,
legacy-schema rejection and persistent-lock exclusion/release. CLI help passed
for all six Python entry points; shell syntax and final diff checks passed.
`.venv/bin/ruff check .` reports **23 pre-existing findings** (11 vendored,
12 elsewhere), confirmed against the original working copy; no new findings
remain. `work/` and `.venv/` path/size/mtime inventories are identical before
and after. An installer help probe exposed that it ignored arguments and
re-extracted pinned packages under `.tools/`; recovery is recorded below.
The installer now handles `--help` before installation. Only software
fixtures/tiny CPU test models ran; no full OpenFOAM CFD or campaign training
was launched.

The probe changed installation provenance and 101 directory timestamps; no
protected paths were added or removed. The original provenance was recovered
from its original writer and retained package index, restored byte-for-byte
(751 bytes, SHA256 `3bf65d22775791d938ba54a0a10ff86d12555a9b0cd63e70bcf6db74da13b37a`),
and the directory timestamps were restored. All 12,495 packaged file contents
match the cached pinned packages. Final protected-tree inventories match the
pre-task baseline. This temporary installer rewrite was a verification
error, rather than an authorized toolchain change.

The historical V2/V4 campaign envelope was Re `200000–1000000`, alpha `−4–10°`,
Tu `0.001–0.005`, reference chord `0.30 m`, pressure `101325 Pa`, temperature
`288.15 K` and turbulence length `0.01c`; derived speed/Mach were approximately
`9.7–48.7 m/s` / `0.029–0.143`. The retained
V4 candidate uses
LE100/TE200/wake250/radial140 (154000 cells), classic SIMPLE, Gauss linear
gradients, corrected diffusion, upwind turbulence, `1e-8` absolute linear
tolerance, `omega minIter 1`, relaxation `0.3/0.3/0.3`, and 48000 iterations
with two-hour production/four-hour validation caps. These caps did not change
acceptance criteria or the shared absolute deadline. Actual wall-normal grading
is derived from first-cell height, domain dimensions and radial cell count;
historical medium E387 and refined-candidate cell expansion ratios were
approximately `1.13657` and `1.09272`. Each retained `mesh_parameters.json` is
authoritative for its geometry and envelope.

The earlier NACA control configurations fixed chord `0.30 m`, Re `500000`,
alpha `4°`, Tu `0.001`, wake cells `120` and SSTLM unless listed as SST below.
Their common settings were linear relative tolerance zero,
`DICGaussSeidel` pressure smoother and one non-orthogonal correction. The base
control used SIMPLEC, pressure/velocity/turbulence relaxation `1/0.9/0.9`,
absolute linear tolerance `1e-8`, and 2000-iteration/900-second caps.
All variants retained their prescribed residual and QC limits.

| NACA control | Effective changes from the stated parent |
| --- | --- |
| Upwind | Base control + upwind turbulence transport |
| Precision | Upwind + absolute linear tolerance `1e-11` |
| Damped transition | Upwind + ReThetat/gammaInt relaxation `0.2` |
| Corrected | Upwind + corrected Laplacian and normal gradients |
| Classic corrected | Corrected + classic SIMPLE, relaxation `0.3/0.3/0.3`, caps 6000 iterations / 1800 seconds |
| Classic precision | Classic corrected + tolerance `1e-11`, caps 9000 / 900 seconds |
| Classic unlimited | Classic precision + tolerance restored to `1e-8`, manual unlimited Gauss linear gradients, warm start from iteration 6000 |
| Gauss-gradient control | Corrected + manual unlimited Gauss linear gradients, `purgeWrite 0`, raw fields retained |
| SST control | Base control + `kOmegaSST`, upwind turbulence |
| SST corrected | SST control + manually corrected terms, 2600-iteration cap |
| SST precision | SST corrected + absolute linear tolerance `1e-11` |

Earlier E387 controls used reference chord `0.3048 m`, Re bounds
`200000–1000000`, alpha `−4–10°`, Tu `0.001–0.005`, wake cells `200` and SSTLM.
Their base used SIMPLEC, relaxation `1/0.9/0.9`, absolute/relative linear
tolerances `1e-8/0`, and 6000-iteration/1800-second caps.

| E387 control | Effective changes from the stated parent |
| --- | --- |
| Relaxed | Base + classic SIMPLE, pressure `0.3`, velocity/turbulence `0.5` |
| Upwind | Base + upwind turbulence transport |
| Upwind damped | Upwind + velocity/turbulence relaxation `0.5` |
| Damped transition | Upwind + ReThetat/gammaInt relaxation `0.2` |
| Corrected | Upwind + corrected Laplacian and normal gradients |
| Classic corrected | Corrected + classic SIMPLE, relaxation `0.3/0.3/0.3` |
| Classic Gauss-gradient | Classic corrected + manual Gauss linear gradients, caps 15000 / 900 seconds, `purgeWrite 0`; warm start 12000 with at most 3000 additional iterations |
| Classic omega precision | Classic corrected + manual omega-only tolerance `1e-11` (other equations `1e-8`), caps 10000 / 900 seconds, `purgeWrite 0`; source 5000 had been purged, so iteration 7000 was used, with at most 3000 additional iterations |

The retained NACA study/diagnostic provenance and E387 diagnostic/stop receipts,
rendered `system` dictionaries and reports record the exact effective inputs,
manual edits, donor states and outcomes. They must accompany any later archival;
warm controls and failed studies remain ineligible as production labels.

## Earlier repair status

Recorded on 2026-10-08 at 12:59 UTC.

**The workflow is not yet qualified for production model training.** The V4
nine-study formal run finished on October 2 with **six accepted and three
failed** studies. Its conditional qualification/campaign controllers are closed;
production CFD and campaign-model training did not start. The original run and
its deadline are preserved as historical records.

The three formal failures were coarse E387 pressure/velocity convergence,
NACA 0012 at +4 degrees pressure convergence, and the fine E387 four-hour
wall-time limit. An October 6 diagnostic continuation of fine E387 converged at
iteration 27,154. On October 8, its original QC was rechecked and actual NPZ
extraction passed force-integration checks. The medium/fine coefficient deltas
also satisfy the original limits. This is separate diagnostic evidence: it does
not replace the failed formal study or qualify a training dataset.
See fine continuation verification.

A new bounded repair pass follows the request to resolve the failures and
validate. Three partition-preserving pressure diagnostics tested GAMG with a
1e-11 inner tolerance on both remaining failures and PCG/DIC at the same
tolerance on NACA. They reached that inner accuracy but retained the nonlinear
oscillations. They were stopped for futility after 1,028–2,948 additional
iterations, with all owned processes cleaned up and the frozen source unchanged.
See recorded stop decision
and final pressure report.

The transition-only trial (ReThetat/gammaInt relaxation 0.3 to 0.1) also
retained the pressure/velocity mode. It was stopped at 12:55 UTC.
No owned processes remained and all frozen source hashes still matched.
Transported transition-variable changes fell, but substantial local velocity and
pressure changes persisted. See transition assessment.

The current convection-only trial launched at 12:58 UTC. It adds a
separate `gradUConv cellLimited Gauss linear 0.5` reconstruction used only by
`div(phi,U)`. The physical gradients used by the turbulence model, original
pressure settings and all original relaxation factors remain unchanged. Bounds
are two four-rank cases, 45 minutes per case and one hour for the phase. No
outcome is yet accepted. This changes the discrete convection operator, so any
selected result still requires fresh formal reference, mesh and domain checks.
See convection experiment plan.

A fresh nine-study formal supervisor is staged but has not prepared or launched
cases. It has a longer provisional eight-hour per-case cap and two concurrent
cases. The staged pressure renderer feature remains unapplied because those
diagnostics did not support selecting it. No original acceptance threshold has
been loosened.

The latest frozen source release passed **164 software tests**. Its production
mesh screen accepted **118 of 120 geometries**; two failures remain excluded.
There are **1,920 planned production cases**, not accepted training samples.
Earlier entries below preserve historical configurations, test counts and
outcomes; they are not current run status.

Read-only current status, including diagnostic phases and process ownership:

```bash
python3 work/validation_repair_oct08/repair_status.py
```

## Software checks

The complete CPU suite passed **88 tests in 13.39 seconds** on 2026-10-01,
including validation, solver-fidelity, pipeline and campaign-deadline regressions:

```bash
OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES='' .venv/bin/python -m pytest -o addopts='' -q
.venv/bin/ruff check --select E9,F,I --exclude ab_upt/_vendor src ab_upt scripts tests
```

The targeted syntax, undefined-name and import checks also passed. Vendored
upstream files are excluded from formatting checks to preserve their source text.
This result follows the selected incompressible numerical settings, gradient
renderer option and one-hour validation timeout cap. Source/configuration edits
after this verification require relevant checks before a new experiment freeze.

The suite covers CST reconstruction and differentiable geometry, deterministic
import/augmentation, geometry-group splits, fixed-atmosphere sampling, rendering,
VTK parsing, QC, extraction integrity and dataset packaging. It also exercises
the actual vendored AB-UPT on small synthetic CPU fixtures: training-only
normalization, held-out geometry separation, checkpoint resume, early stopping
and test timing. Synthetic fixtures establish software behavior, not aerodynamic
prediction accuracy.

Targeted campaign tests passed for durable acceptance before raw cleanup,
interrupted-cleanup resume, source-change rejection, invalid/nonfinite serialized
samples, timeout cleanup of an owned subprocess tree while an unrelated process
survives, cancellation while waiting for GPU availability, and rejection of
existing cases with incompatible solver-family, turbulence-model or pressure/shear metadata. A
mocked deadline test verifies that CFD receives the overall deadline minus the
24-hour reserve while training retains the full overall deadline. Reference tests
cover numeric UIUC conversion and comparison without out-of-range alpha
extrapolation. Validation tests enforce the predeclared scientific checks, direct
physical states and constant first-cell sizing, immutable input provenance, and
closed-gate cancellation. Pipeline tests verify stage handoff, failed-gate
rejection, signal forwarding, resume provenance and surviving-child ownership.
Extraction checks the turbulence-model tag against both the configured model and
the actual `RASModel` dictionary entry. Tests reject missing or mixed model tags
in datasets, validation samples and checkpoints, including otherwise valid sample
checksums. Rendering tests also cover explicit turbulence convection,
nonorthogonal correction and transition-equation relaxation controls; QC requires
the convergence marker to belong to the final solver time block.

The full model implementation is included under `ab_upt/_vendor/modules`, pinned
to Emmi AI commit `2211068fd58600c52ed38de692f020e2d2b7c987`, with separate
[ENPL license](../ab_upt/_vendor/LICENSE), attribution and source hashes. CPU
software tests do not establish completed RTX 4080 SUPER training on CFD data.

## Environment and prepared data

The local `.venv` uses `scripts/setup_python.sh` and `requirements.lock.txt`.
OpenCFD OpenFOAM **v2512** is installed privately at
`.tools/openfoam2512-root/usr/lib/openfoam/openfoam2512`; `scripts/environment.sh`
selects it. Foundation 14 is not the execution target, although an earlier
Foundation tutorial contributed mesh-topology provenance.

The AeroSandbox import has 96 selected sources. Its manifest records 2,174
examined files, 1,876 accepted unique candidates and 298 rejections. Preparation
adds 24 seeded CST variants, producing 120 geometries in 96 leakage-control groups
and 1,920 planned conditions:

| Split | Geometry groups | Geometries | Planned cases |
| --- | ---: | ---: | ---: |
| Train | 72 | 88 | 1,408 |
| Validation | 13 | 18 | 288 |
| Test | 11 | 14 | 224 |

Sources: `data/uav_airfoils/import_manifest.json` and
`work/uav_campaign/manifests/cases_summary.json`. These are planned counts, not an
accepted dataset. The profile uses fixed sea-level atmosphere, chord 0.30 m,
Re 200,000–1,000,000, incidence −4° to 10°, Tu 0.1–0.5%, and derived Mach
approximately 0.029–0.143.

## Earlier 76,000-cell mesh screening

All **120/120 earlier campaign meshes passed** the mesh-screening policy, recorded
in `work/uav_campaign/mesh_screening.json`. Increasing wake cells from 120 to 200
raised the base mesh from approximately 60,000 to 76,000 cells while preserving
near-wall first-cell spacing and all acceptance thresholds. The initial mesh
version failed the aspect-ratio limit, reaching approximately 108,296 against
100,000; some geometries also failed the 0.05 minimum face-weight check. The
refinement resolves both reported failures.

Earlier meshes and reports are retained under
`work/uav_campaign/meshes_initial_wake120` and
`work/uav_campaign/mesh_screening_initial_wake120.json`. Screening every geometry
is useful preparation but does not replace mesh/domain convergence of aerodynamic
coefficients.

## Preliminary CFD evidence

Actual mesh generation, parallel `rhoSimpleFoam`, reconstruction and VTK export
were exercised on NACA 0012 at Re 500,000 and alpha 4°. The original 6,000-iteration
run reached solver end but **failed QC**: pressure, turbulent kinetic energy and
energy residuals exceeded limits, and residual control did not converge. Normal
process exit was not treated as acceptance.

Its QC record reports maximum wall y+ = 0.601 and final-snapshot Cl = 0.459224,
Cd = 0.00884698. These are failed-run diagnostics, not validated aerodynamic
results. That diagnostic mesh passed the explicit `wall_resolved_2d` policy;
generic `checkMesh` aspect-ratio/determinant warnings remain in its record.

| Evidence | Location relative to repository root |
| --- | --- |
| Original pilot QC | `work/uav_pilot/cases/ed42457497f9fe081687/qc.json` |
| Original solver history | `work/uav_pilot/cases/ed42457497f9fe081687/log.rhoSimpleFoam` |
| Solver-precision comparison | `work/uav_solver_tight/reports/solver_precision_comparison.json` |
| Surface-extraction diagnostic | `work/uav_solver_lowmach/reports/pilot_diagnostic.json` |
| Additional failed NACA low-Mach trial | `work/uav_solver_lowmach/cases/ed42457497f9fe081687/qc.json` |
| Interrupted E387 trial | `work/e387_lowmach/cases/273501a790071f8a2e3b/qc.json` |

The extraction diagnostic references the original `work/uav_pilot` fields even
though its report is stored under `work/uav_solver_lowmach/reports`. It explicitly
records `qc_passed: false`. With the fixed OpenFOAM-to-body shear sign of −1,
surface integration agreed with matching force coefficients to absolute errors
of approximately 6.77e-6 in Cl, 3.41e-6 in Cd and 2.02e-5 in Cm. This supports
the extraction convention for that case; it does not repair failed solver QC.

Additional compressible trials, including absolute-tolerance experiments, have
not established acceptance. The retained NACA low-Mach trial failed residual and
force-stability checks. The interrupted E387 trial retained a nonzero exit,
incomplete solver state and mismatched/missing export times and was rejected.
Stable force coefficients or apparent experimental agreement do not override
these failures.

A distinct `simpleFoam` incompressible transition family is being evaluated using
the installed OpenCFD v2512 `T3A` tutorial conventions. Its kinematic gauge pressure
and kinematic wall shear require different normalization from the compressible
family. Solver-family and unit metadata must agree across cases, dataset schema
and checkpoints. Mach is passive metadata for incompressible labels, with no
independent compressibility physics. Twenty-two focused checks passed after the
incompressible implementation was added; the actual NACA and E387 benchmarks are
still being evaluated under `work/uav_incompressible_pilot` and
`work/e387_incompressible`. No passed incompressible gate is claimed.

### Fully turbulent control: pressure-correction limiter

An isolated NACA 0012 **fully turbulent `kOmegaSST` control** used the same
60,000-cell mesh, Re approximately 500,000, alpha 4°, Tu 0.1%, SIMPLEC with
velocity/turbulence relaxation 0.9, upwind turbulence transport and four MPI
ranks. Its forces became quiet, but pressure failed the unchanged `1e-6` initial
residual limit. Two independent continuations used the identical reconstructed
iteration-2000 fields, with hashes and literal dictionary changes retained:

| Diagnostic | Linear tolerance | Laplacian / snGrad correction | Final iteration | Final pressure initial residual |
| --- | ---: | --- | ---: | ---: |
| SST control | 1e-8 | Limited 0.5 | 2000 | 1.0780e-4 |
| Tighter linear solve | 1e-11 | Limited 0.5 | 2600 | 1.2314e-4 |
| Full correction | 1e-8 | Corrected | 2140 | 9.8832e-7 |

Full correction reached OpenFOAM's residual-control convergence after 140
continuation iterations, with aligned force, VTK and y+ output times. Overall
QC remains **false** because this isolated continuation contains only 140 force
samples against the required 300; no threshold was relaxed and histories from
different schemes were not merged. Tightening the linear tolerance alone did
not remove the plateau during its 600-step continuation. Its final field export
also remained at 2500 because end time 2600 was outside the 500-step write
interval, producing separate time-alignment failures.

The controlled comparison identifies the non-orthogonal correction limiter as
a cause of the pressure plateau in this SST case. It does **not** validate the
transition model, experimental agreement, campaign accuracy or a training dataset.
Reports and preserved provenance are in
`uav_incompressible_sst_control`,
`uav_incompressible_sst_precision`
and `uav_incompressible_sst_corrected`.

## Experimental reference and pending gates

Official UIUC Volume 4 E387 data are retained in
[data/reference/uiuc_e387_vol4](../data/reference/uiuc_e387_vol4): raw numeric files,
a 112-row clean CSV, nominal geometry, report, source URLs, hashes and attribution.
Prescribed comparisons use measured tuples Re 300,289 / alpha 4° / Cl 0.817 /
Cd 0.0105 and Re 500,094 / alpha 4.02° / Cl 0.833 / Cd 0.0084.

The clean, untripped E387(E) specimen had chord 0.3048 m and reported mean geometry
deviation of 0.231 mm from nominal. This workflow uses nominal coordinates followed
by CST fitting and trailing-edge closure, so it does not reproduce the measured
specimen exactly. Reported axial turbulence with installed apparatus is about
0.075–0.0842% with a 3 Hz high-pass filter over relevant measured Reynolds numbers;
unfiltered values are approximately 0.142–0.158%. Prescribed Tu 0.08% and a 0.15%
sensitivity case retain that ambiguity. Exact atmosphere, Mach and a matching
turbulence length scale are unavailable.

`scripts/run_validation.py` records a fixed plan, per-study results and
`validation_gate.json`. It requires accepted QC/extraction, medium/fine and domain
agreement, two E387 comparisons, and NACA symmetry/sign checks. Predeclared
absolute tolerances are:

| Check | Cl | Cd | Cm |
| --- | ---: | ---: | ---: |
| Medium/fine and domain changes | 0.01 | 0.0005 | 0.002 |
| E387 experimental comparison | 0.05 | 0.002 | Not used |
| NACA 0012 zero incidence | 0.005 | Not used | 0.002 |

These are engineering pilot criteria, not measured experimental uncertainty.
The study does not validate every airfoil, all separated conditions, or Reynolds
numbers above approximately 500,000. Campaign execution remains gated until the
study passes for the exact source and configuration hashes.

`scripts/run_pipeline.py` shares one 168-hour deadline across validation, CFD and
training. It retains stage logs under `work/uav_run`, case evidence under
`work/uav_campaign`, and waits for existing GPU jobs without terminating them.
The final 24 hours are reserved for GPU availability and training by stopping new
CFD submissions at that boundary; this is not a guarantee of training completion.
After a passing gate, accepted coverage, GPU throughput, held-out field/force
accuracy and trained checkpoint artifacts still need to be measured. Optimizer
comparisons, independent CFD checks of optimized shapes and 3D UAV design remain
later research work.

## NACA transition-model numerical acceptance

A subsequent NACA 0012 `simpleFoam` / `kOmegaSSTLM` diagnostic **passed every
unchanged numerical QC check** at iteration 8,369. This is numerical acceptance
of one warm-start case, not the formal experimental/mesh validation gate or a
production training sample. Conditions were Re 499,999.7, alpha 4°, Tu 0.1%,
chord 0.30 m on the original accepted 60,000-cell mesh, with four MPI ranks.
The successful setup used classical SIMPLE, pressure/velocity/all-turbulence
relaxation 0.3, upwind turbulence convection, corrected Laplacian/snGrad terms,
unlimited Gauss linear gradients, DICGaussSeidel pressure smoothing, one
nonorthogonal corrector, absolute linear tolerance 1e-8 and relTol 0.

Both continuations below started from independently copied, hash-verified fields
at iteration 6,000 of the same classical baseline. No force histories were merged
and no nonlinear acceptance thresholds were changed.

| Study | Gradient scheme | Linear tolerance | Iteration interval | Final pressure initial residual | Overall QC |
| --- | --- | ---: | ---: | ---: | --- |
| Classical baseline | Cell-limited Gauss linear 1 | 1e-8 | 0–6000 | 4.2594e-5 | Failed |
| Mature precision diagnostic | Cell-limited Gauss linear 1 | 1e-11 | 6000–7710 | 4.8695e-5 | Failed |
| Unlimited-gradient diagnostic | Gauss linear | 1e-8 | 6000–8369 | 9.9809e-7 | Passed |

The passing continuation took 127.98 seconds including reconstruction/export.
Final Cl/Cd/Cm were **0.453819692 / 0.009279530 / 0.000203674**. Their last-300
standard deviations were 5.19e-5 / 3.04e-6 / 6.26e-6, with maximum wall y+ 0.599887.
All transport residuals passed their existing limits; solver, force, VTK and y+
endpoint times agreed. Kinematic pressure/shear extraction reproduced matching
force and moment coefficients with absolute errors below 1.14e-8.

The failed baseline had quiet integrated forces but localized field changes:
between iterations 5,500 and 6,000, maximum velocity change was 8.24% of freestream
speed and maximum Cp change was 0.0196 near the upper boundary layer at x/c≈0.437.
Its maximum local continuity error over the final 300 iterations was only
3.19e-10. Thus good continuity and integrated forces alone would have hidden
nonstationary field labels. This comparison supports retaining the pressure and
field-quality gates; it does not identify those pseudo-iteration changes as
physical unsteadiness.

Provenance, copied-field hashes and literal scheme differences are retained in
`study_provenance.json`.
The passing QC,
extraction diagnostic
and late-field comparison
are retained. The extraction report explicitly sets `training_eligible: false`;
its manifest remains unextracted and no dataset was packed from this study.

The renderer now accepts `solver.gradient_scheme` as exactly
`cellLimited Gauss linear 1` (unchanged default) or `Gauss linear`. A golden
regression and complete case-rendering test reproduce the exact successful
`fvSchemes` dictionary. Production numerical settings and formal validation
remain separate decisions; this diagnostic does not establish experimental
accuracy, mesh/domain independence, campaign coverage or trained-model accuracy.

### E387 transition control: classical SIMPLE with unlimited gradients

The matched E387 continuation at Re 300,289, alpha 4°, Tu 0.08% and chord
0.3048 m passed every unchanged case QC check. It began from the retained,
reconstructed iteration-12000 fields of the classical SIMPLE baseline. The only
numerical change was the gradient alias from `cellLimited Gauss linear 1` to
`Gauss linear`; pressure, velocity and turbulence relaxation remained 0.3,
linear tolerance remained `1e-8`, turbulence convection remained upwind, and
Laplacian/snGrad correction remained fully corrected. Eighteen input-field hashes
and the literal dictionary diff are retained with the diagnostic.

Residual control converged at iteration **14518**, after 2518 continuation steps
and 91.0 seconds. Final initial residuals were pressure `9.997e-7`, Uz `1.387e-6`,
k `3.967e-6`, ReThetat `1.857e-6` and gammaInt `2.254e-6`. Maximum y+ was 0.3122;
force, VTK and y+ times all matched 14518. The last 300 force samples had relative
standard deviations `4.34e-5` for Cl and `1.80e-4` for Cd. No LM lambda-iteration
warnings occurred in that final window. In contrast, an earlier continuation
that tightened only the omega linear tolerance to `1e-11` still failed pressure
and velocity residual limits after 3000 additional steps; its pressure residual
was `3.627e-5`.

Extraction produced 360 surface points and 30,000 volume points. Surface-integrated
force differences from the exported coefficients were `2.40e-7` for Cl and
`4.42e-8` for Cd. At the exact experimental Reynolds number and incidence, exported
Cl = 0.82487568 and Cd = 0.01162824 gave absolute errors 0.00787568 and 0.00112824
against UIUC Cl = 0.817 and Cd = 0.0105. This passes the previously declared
engineering tolerances of 0.05 and 0.002 for this one condition.

This remains a **warm-start diagnostic excluded from training**. It does not
establish fresh-start robustness, mesh or domain independence, the second E387
condition, or complete physical validation. The nominal/CST geometry and tunnel
uncertainties described above remain applicable. Evidence is retained in the
E387 diagnostic report,
input provenance,
case QC,
reference comparison
and the omega-only control.

## First fresh-start validation: findings at 2026-10-01 15:04 UTC

The eight-case run under `work/uav_validation` started from uniform fields with
the frozen unlimited-gradient configuration. At this snapshot the two NACA cases
are still running. **The first gate cannot pass:** the domain comparison and the
medium/fine pitching-moment comparison already fail, and the Tu case stopped
without meeting all residual limits. No production CFD or training has started.

| Completed E387 study | Case QC/extraction | Cl | Cd | Cm |
| --- | --- | ---: | ---: | ---: |
| Coarse, 37,240 cells | Passed | 0.838526 | 0.0115523 | -0.0878975 |
| Medium, 76,000 cells | Passed | 0.826012 | 0.0116657 | -0.0857625 |
| Fine, 148,960 cells | Passed | 0.834754 | 0.0115233 | -0.0881337 |
| Larger domain, 76,000 cells | Passed | 0.852165 | 0.0111933 | -0.0910313 |
| Second Reynolds number | Passed | 0.837982 | 0.00946339 | -0.0856664 |
| Tu sensitivity | Failed at 16,000 iterations | — | — | — |

Both experimental comparisons pass their pilot tolerances. Medium/fine absolute
differences are Cl 0.00874263, Cd 0.000142337 and **Cm 0.00237122 > 0.002**.
Domain differences are **Cl 0.0261535 > 0.01**, Cd 0.000472323 and
**Cm 0.00526883 > 0.002**. The Tu case ended after 1774.6 seconds with pressure
residual 1.18725e-6 and Uz residual 2.12052e-6, above their 1e-6 and 2e-6 limits.
These results are retained; no thresholds were relaxed or failed labels packed.

The original larger-domain study also changed resolution: keeping cell counts
fixed increased every wake interval by 38.46%, and a representative inner radial
interval by 15.47%. Local upstream Tu additionally changed by about 5% through
decay. A separate fresh-start diagnostic therefore extends the domain while
approximately preserving radial and wake spacing (103 radial cells, 221 wake
cells, wake grading 27.263687; 82,606 total cells). It is running under
`work/e387_domain_matched_growth`, is excluded from training, and cannot
automatically replace a failed formal result.

Surface integration attributes 83% of the net medium/fine moment difference to
upper-surface pressure over x/c 0.7–1. At x/c 0.85 and normal distance 0.001c,
stored gammaInt changes from 0.617 to 0.241 between meshes; nut/nu changes from
2.545 to 1.264. The fine solution also retains measurable iteration-to-iteration
relaxation. Separate, bounded continuations on both unchanged meshes will test
stopping error before choosing a new mesh. Stored gammaInt is not gammaIntEff,
and wall-shear zero crossings are not asserted to be transition onset.

Late logs show another numerical issue: omega is usually skipped because its
linear residual is just below 1e-8. Occasional omega updates precede pressure
spikes on both E387 meshes and the zero-incidence NACA case. This motivates a
controlled omega-accuracy test after the unchanged-numerics continuations; it
does not establish physical flow unsteadiness.

The original records include the formal report (`work/uav_validation/study_report.json`),
accepted-case plots (`work/uav_validation/plots/accepted_f50ffec34ebe/`),
moment partition (`work/uav_validation/reports/mesh_moment_diagnostic.json`),
boundary-layer fields (`work/uav_validation/reports/aft_boundary_layer_diagnostic.json`),
omega update events (`work/uav_validation/reports/omega_update_pressure_events.json`).
The exact 125-file source snapshot is archived in
`source_snapshot.zip`, with its hash and
verification receipt. Revised attempts must retain the original shared deadline,
**2026-10-08 13:53:46 UTC**, rather than restarting a new week.

The first formal run finished at **15:18 UTC** with six accepted cases and two
numerical failures. NACA 0012 at positive incidence passed at iteration 14790
(Cl 0.4497153, Cd 0.00943665, Cm 0.000849168). The zero-incidence case stopped at
16000 with pressure residual 1.99021e-6; its other residuals passed. The final
gate has five required checks that do not pass: Tu-case QC, zero-incidence-case
QC, medium/fine comparison, domain comparison, and the symmetry check (unassessed
because the failed zero-incidence case has no accepted coefficients). The pipeline exited at validation
and did not start production or training; separate diagnostic continuations
remain in progress. See the immutable completed
first validation gate (`work/uav_validation/validation_gate.json`).

## Omega controls completed, 2026-10-01 15:59 UTC

The original source and formal artifacts remained unchanged through all control
runs; the final provenance receipt
confirms that their owned solver sessions have ended. None of these controls is
a training label or a replacement for the failed formal gate.

Forcing at least one omega linear iteration (`minIter 1`) fixed the concrete
skipped-update defect. The zero-incidence NACA continuation passed its unchanged
original QC at iteration 22802: Cl = 7.09e-7, Cm = -4.99e-8, Cd = 0.00674383,
maximum y+ = 0.2093. Its 6802 omega solves all performed an iteration. This remains
a warm-start diagnostic.

The E387 medium, fine and spacing-matched larger-domain controls used deliberately
ten-times-tighter nonlinear residual targets, and all failed those stricter
targets at their fixed 24000-iteration endpoints. No extraction was promoted.

| Control endpoint | Cl | Cd | Cm | Original residual limits met at endpoint? |
| --- | ---: | ---: | ---: | --- |
| Medium | 0.82967194 | 0.01135812 | -0.08509241 | Yes |
| Fine | 0.82151675 | 0.01163620 | -0.08380816 | No |
| Larger domain, matched spacing | 0.83206653 | 0.01099949 | -0.08503274 | Yes |

Endpoint medium/fine differences are 0.00815519 / 0.000278076 / 0.00128425
for Cl/Cd/Cm; domain differences are 0.00239459 / 0.000358628 / 0.000059671.
These are below the original comparison scales, but **do not establish a passed
comparison**, because the controls failed their prescribed QC and the fine run
never met even the original residual limits. Its final pressure and Uz residuals
were 1.880e-6 and 2.600e-6.

Successive fine-grid lift excursions decreased from 0.01129 to 0.00485, consistent
with a damped iterative transient. This is not evidence of physical flow
unsteadiness. Last-1000-step near-body field changes remained measurable:
RMS delta-U/U-infinity = 0.000444, RMS delta-Cp = 0.000539, and maximum delta-Cp
= 0.00983. Coefficient stability alone does not establish pointwise field
stationarity. See the final comparison
and history plot.

The selected next candidate keeps all original residual, force, grid/domain,
reference and y+ acceptance limits. It adds omega `minIter 1`, corrects domain
spacing, and increases maximum iterations to 48000. This candidate allowed
7200 seconds for validation and 3600 seconds per production case. Fresh uniform
initialization and a new eight-case gate are required. The original week deadline
remains 2026-10-08 13:53:46 UTC.

## Revised fresh-start validation launched, 2026-10-01 16:07 UTC

The reviewed revision passed **154 tests in 25.82 seconds**, owned-code Ruff
checks and the pinned OpenCFD v2512 preflight. Its 130-file source archive has
SHA-256 `0790a6c32a89169cb60d9ee574240e7a0aeb5e966ed8e5a30318a7f4891bfb07`.
The software receipt,
revision receipt and
inherited budget plan preserve the checks,
exact inputs and unchanged deadline. Source/configuration/README are frozen
again for the new gate under `work/uav_validation_v2`.

Additional software checks cover joint operating-condition coverage, interruption
recovery, deadline inheritance, GPU wait/CPU fallback, and checkpoint-matched
inference sampling. Evaluation now includes quarter-chord pitching-moment MAE;
reintegrating all six accepted first-pilot snapshots in float32 gives maximum
absolute Cm discrepancy 8.95e-8. This checks quadrature, not surrogate accuracy.
Reported field errors explicitly describe their biased sampled-point population,
rather than claiming physical-volume-weighted error.

This pipeline reserves the final 36 hours for training. It waits at most one hour
for a busy GPU, then uses four CPU threads. No production labels or trained model
exist at launch; a passed fresh gate is still required before production begins.

By 16:28 UTC the fresh coarse and medium cases had passed, at iterations 19300
and 9162, in 938.3 and 1158.2 seconds respectively. Their Cl/Cd/Cm values are
0.83825773 / 0.01123176 / -0.08692805 and
0.82871526 / 0.01138292 / -0.08500750. The other six studies are still pending
at this snapshot; these two individual acceptances do not pass the whole gate.

A same-mesh comparison of the accepted fresh medium endpoint and the earlier
24000-iteration omega control verified identical mesh topology and coordinates
up to roundoff. Force differences are Cl -0.00095665, Cd +0.00002480 and
Cm +0.00008491. Near-body volume-weighted RMS differences are 0.00151 in U/Uinf
and 0.000570 in Cp, with local maxima 0.0385 and 0.00933. Stored y-vorticity has
1.84% relative RMS difference near the airfoil and 2.40% over the training box;
these are volume-weighted CFD comparisons, not surrogate metrics. The local
gammaInt difference reaches 0.144. This records initialization/stopping
repeatability, not a rigorous uncertainty bound or pointwise stationarity proof.
The warm control remains failed under its stricter QC and excluded from training.
See the repeatability report (`work/uav_validation_v2/reports/medium_cold_warm_repeatability.json`).


## Revised validation progress, 2026-10-01 17:07 UTC

Four of the eight fresh studies are individually accepted: coarse, medium,
larger domain and the second E387 experimental condition. The full gate is
still running; production CFD and campaign training have not begun.

The matched-spacing larger domain accepted at iteration 9886 in 1582.5 seconds,
with Cl/Cd/Cm = 0.83116061 / 0.01106745 / -0.08501059. Its absolute differences
from the fresh medium result are 0.00244534 / 0.00031547 / 0.000003085,
all below the unchanged 0.01 / 0.0005 / 0.002 limits.

At Re 500094 and alpha 4.02 degrees, the second E387 condition accepted at
iteration 22037 in 2263.8 seconds, with Cl/Cd/Cm =
0.83914471 / 0.00920403 / -0.08560507. Against the reference Cl/Cd 0.833 / 0.0084,
the absolute errors are 0.00614471 and 0.00080403, within the predeclared pilot
limits of 0.05 and 0.002. These engineering tolerances do not represent
experimental uncertainty. The medium reference condition also satisfies these
limits. The fine-grid comparison and the three remaining cases are pending.


By 17:15 UTC all six E387 studies were accepted. The fresh fine case completed
at iteration 12167 in 3999.0 seconds, with Cl/Cd/Cm =
0.82175714 / 0.01144039 / -0.08362895 and maximum y+ 0.32355. Its absolute
medium/fine differences are 0.00695813 / 0.0000574645 / 0.00137855, all below
the unchanged 0.01 / 0.0005 / 0.002 limits. This comparison passes the pilot
criterion; three levels alone, without monotonic/asymptotic evidence, do not
justify a Richardson extrapolation or a formal uncertainty bound.

The Tu sensitivity case accepted at iteration 8672 in 1315.9 seconds, with
Cl/Cd/Cm = 0.82894135 / 0.01135460 / -0.08500151. Relative to nominal Tu, the
changes are +0.00022608 / -0.0000283215 / +0.0000059903. This is a local
sensitivity result, not proof of negligible Tu dependence over the dataset.
The two NACA 0012 cases and the final whole-gate assessment remain pending.


## Remaining NACA check, 2026-10-01 17:33 UTC

NACA 0012 at zero incidence accepted at iteration 13426 in 1510.7 seconds.
Cl = 3.63269e-7 and Cm = -4.19822e-8 satisfy the original symmetry limits;
Cd = 0.00682971 and maximum y+ = 0.209284. Seven of eight studies are now
individually accepted, with no production campaign or campaign training yet.

The +4-degree case is still running. Its first 16931 iterations show a bounded
numerical oscillation with a period of about 793 SIMPLE iterations. Across the
last 6000 iterations, pressure's first initial residual spans 1.282e-5 to
2.162e-5 with nearly flat median trend, above the 1e-6 limit. Lift excursions
remain approximately 0.000902 after accounting for slow mean drift. The latest
300-step Cm standard deviation is 0.000229, above the actual acceptance scale
of 0.01 times max(abs(mean Cm), 0.01), here 0.0001. This scale differs from the
report-only relative-standard-deviation denominator floor of 0.001.

Every equation continues to solve: there are no skipped linear solves, fatal or
nonfinite values, negative-k events, or growing continuity errors in the audited
window. SIMPLE iteration count is not physical time; these observations do not
establish physical flow unsteadiness. The original 48000-iteration/7200-second
formal caps remain active. A separate matched-relaxation diagnostic is being
prepared; it cannot supply training labels or replace the fresh validation gate.
See the read-only trend audit (`work/uav_validation_v2/reports/naca_positive_trend.json`).

## Completed second validation, 2026-10-01 18:02 UTC

The complete v2 gate **failed**. Seven of eight fresh studies passed individually;
NACA 0012 at +4 degrees reached the 48000-iteration cap without convergence.
Its final initial pressure and vertical-velocity residuals were 1.75995e-5 and
2.45041e-6, above the unchanged 1e-6 and 2e-6 limits. Its final 300-iteration
Cm standard deviation and half-window drift were 0.00016056 and 0.00027418,
also above their 0.0001 and 0.0002 limits. The case remained finite, with maximum
y+ 0.31586; a bounded numerical cycle is not an accepted steady solution.
The positive-incidence sign test was left unassessed because this case failed QC.

The completed gate and receipt are preserved in
completed_validation_gate.json
and completed_validation_receipt.json.
All 130 frozen source hashes remained unchanged. No production campaign or
campaign training was launched. The original deadline remains
2026-10-08 13:53:46 UTC; a later revision does not receive a new week.

The matched restart experiment at iteration 21000 found that lowering all
relaxation factors from 0.3 to 0.15 stretched the cycle from about 790 to 1850
iterations but retained roughly 86–90% of the force-cycle excursions. The 0.3
control finished at 31000; the 0.15 treatment stopped at the declared main-stage
guard when formal validation ended, after 8880 complete new iterations.
Interruption-related missing-field flags are not evidence of physical divergence.
This experiment does not support adopting 0.15. Neither restart is a training
label. See the final relaxation assessment.

## Streamwise refinement diagnostic, 2026-10-01 18:13 UTC

Refining only the two trailing surface blocks from 100 to 150 cells increased
the mesh from 76000 to 86000 cells and reduced surface spacing near x/c 0.425
from 0.01219 to 0.00810. Domain size, radial counts, first-cell-height policy,
physics, relaxation and QC were unchanged. Mesh QC passed. An earlier 200-cell
trial failed the existing face-weight limit at block interfaces and was never
used for a flow solve.

Seven primary fields were interpolated from the isolated iteration-21000 donor;
flux and derived fields were recomputed. Two wall-adjacent cells retained their
initial values, so startup is explicitly treated as a mapping transient.
The refined diagnostic ran 10000 additional iterations in 517.4 seconds and
**failed** original pressure/velocity convergence criteria: final initial
residuals were 6.12603e-6 and 3.46607e-6. Its force-window criteria passed and
maximum y+ was 0.31620, but a smaller recurring cycle remained. This is evidence
of mesh sensitivity, not proof of convergence or physical unsteadiness.

No diagnostic fields were extracted or promoted. See the
complete diagnostic receipt.
Any selected numerical change still requires fresh formal validation before
production labels or model training can begin.

## Isolated SIMPLEC comparison, 2026-10-01 18:31 UTC

An independent copy of the exact 76000-cell iteration-21000 restart changed only
`SIMPLE.consistent` from `no` to `yes`. All relaxation factors stayed at 0.3;
omega still required an update, and all physics, spatial schemes and acceptance
criteria were unchanged. This differs from the older SIMPLEC trials, which used
higher relaxation factors and did not enforce an omega update.

The diagnostic completed 10000 additional iterations in 621.7 seconds and failed
the original residual and moment-stability checks. Final initial residuals were
1.32018e-5 for pressure and 2.74394e-6 for vertical velocity. The last-6000 pressure
median was 1.65782e-5, versus 1.65947e-5 for the matched classical-SIMPLE control;
late lift excursions remained approximately 0.0009 in both. This isolated switch
does not support changing the production coupling algorithm. No diagnostic
fields were extracted or promoted, and all 130 frozen source hashes remained
unchanged. See the final SIMPLEC assessment.

## Further numerical controls, 2026-10-01 18:55 UTC

The balanced 110000-cell mesh (LE100/TE200/wake250/radial100) passed mesh QC but
its mapped restart failed to converge within the declared 1800-second limit.
There were 9413 complete new iterations, followed by an interrupted partial
iteration 30414. The last-3000 pressure median was 4.251e-4, with an almost flat
trend. A new approximately 30.85-iteration pressure-force mode had lift and
moment excursions about 0.001262 and 0.000719. It is distinct from the original
approximately 790-iteration mode. Saved fields every 500 iterations undersample
the new mode, so differences between those fields cannot uniquely locate its
cause. Missing final turbulence residuals and export mismatches partly reflect
the timeout interruption; complete parsed steps stayed finite. See the
balanced-mesh assessment (`work/naca_balanced_mesh_diagnostics/te200_le100_wake250/flow_diagnostic/reports/FINAL_ASSESSMENT.md`).

A separate 76000-cell restart changed only the default and velocity/turbulence
gradient reconstruction from unlimited Gauss linear to unlimited leastSquares.
The exact common iteration-21000 state and all other numerical controls were
preserved. This diagnostic diverged: pressure/velocity disturbances grew within
the first four iterations despite converged pressure linear solves, followed
by force and transport-variable blow-up. MPI reported SIGFPE at iteration 21018,
after 17 complete force records and 14.73 seconds. The later exception location
inside `pow4` does not identify the initiating gradient. All owned processes
exited and all frozen inputs remained unchanged. This setting is rejected for
production; see the failure assessment.

Two attempts to preserve the original LE80 surface discretization while
increasing the outer leading-edge grading were rejected by the unchanged mesh
quality limits and never ran a flow solve. Their exact LE surface coordinates
were preserved, but altered outer nodes changed actual wall-normal heights
slightly despite a fixed nominal first-height target. These attempts remain
under `work/naca_le80_farfield_grading_diagnostic`.

The 231000-cell and 154000-cell radial140 diagnostics are still running at this
report timestamp. Both use the original Gauss/SIMPLE controls and a declared
nearest-cell initialization. An earlier interpolation attempt for the 231000-cell
mesh crashed before flow execution and is archived separately. No running or
failed diagnostic is an accepted label or a substitute for fresh validation.

## Finest mapped diagnostic, 2026-10-01 19:02 UTC

The 231000-cell case reached its predeclared 1800-second cap after 4241 complete
new iterations. Its last complete pressure and vertical-velocity initial
residuals were 1.97694e-5 and 4.48698e-5, so it did not pass convergence. The
last-1000 lift, drag and moment slopes per 1000 iterations were +0.0041874,
−0.00074270 and +0.00092312. These trends indicate continued adjustment; a
small detrended oscillation does not establish stationarity.

No strong counterpart of the 110000-cell case's fast cycle was established:
the strongest short-period bin had fitted lift and moment excursions of only
3.43e-6 and 1.68e-6. All complete steps remained finite, all solver ranks exited,
and source, prepared-input and donor hashes remained unchanged. The cap and
remaining drift prevent treating this diagnostic as a converged mesh study.
See the terminal assessment (`work/naca_balanced_mesh_diagnostics/te300_le150_wake375_radial140/flow_diagnostic/reports/final_assessment.json`).

The 154000-cell run and a separately reviewed original-mesh pressure-correction
test remain diagnostic work in progress. The latter changes only
`nNonOrthogonalCorrectors` from 1 to 2, retaining the exact iteration-21000 state,
physics, relaxation and all acceptance limits. Neither changes the failed V2
gate or authorizes production labels.

## Completed pressure-correction and radial-refinement tests, 19:24 UTC

The extra pressure-correction test completed 10000 new iterations in 670.2
seconds and failed the unchanged pressure, velocity and moment-stability
criteria. Its pressure median and approximately 790-iteration force cycle
matched the original control closely. The additional inner pressure solve
therefore provides no evidence of useful damping of the outer nonlinear cycle.
See the result.

The 154000-cell mapped test completed 10000 new iterations in 1508.0 seconds.
It passed force-window, y+, mesh and final-export consistency checks but failed
pressure/velocity convergence: final initial residuals were 1.38353e-6 and
3.23655e-6. Pressure and velocity decreased over the last 1000, 3000 and 6000
iterations; successive slow force excursions and several wall-shear/wake-field
increments also contracted. Other field increments remained nonmonotone.

This evidence justifies one separately bounded continuation, not acceptance of
the current result. The continuation will retain the exact same mesh, saved
processor fields/flux, numerical operators and QC, without remapping. Its cap
is another 10000 iterations or 1800 seconds within the original week deadline.
The independent decision and supporting trends (`work/naca_balanced_mesh_diagnostics/te200_le100_wake250_radial140/flow_diagnostic/reports/continuation_decision.json`)
are retained. Preparation is in progress at this timestamp; it has not launched.

A separate 24-state protocol proposes cold-start numerical feasibility checks
on five additional geometry groups, production-Tu NACA controls and an E387
anchor. NeuralFoil proposes incidence for the mission section-lift targets;
those estimates are not CFD labels or verified mission feasibility. One
unreachable target remains an explicit boundary probe. The sparse design cannot
validate the whole rectangular envelope, even if every case passes. Cases are
prepared but execution is held while selecting the numerical recipe; see the
prospective protocol and
prelaunch clarification.

## Refined continuation and domain repair, 2026-10-01 19:40 UTC

The unchanged 154000-cell continuation passed original QC at iteration 34065
after 3065 additional iterations and 224.4 seconds. Final initial pressure and
vertical-velocity residuals were 9.99018e-7 and 1.75175e-6. All field, force,
y+ and VTK times agree; maximum y+ was 0.31783. Restart increments closely
matched the preceding uninterrupted solution. All original source/input hashes
were verified and every owned solver exited. No NPZ was extracted or promoted.
Local Cp/intermittency variation remains measurable, so this is acceptance
under declared numerical tolerances, not pointwise stationarity or validation
of the full recipe. See the final assessment (`work/naca_balanced_mesh_diagnostics/te200_le100_wake250_radial140/continuation_diagnostic/reports/final_assessment.json`).

Mesh-only preparation of the candidate's eight formal studies found an enlarged-
domain defect: 24 low-weight faces at the far leading/trailing block interface.
Matching the original outermost leading-arc interval by changing its grading
alone still failed mesh QC. Both failed preparations are retained.

A matched LE140/G20 original-domain/enlarged-domain pair passed unchanged mesh
QC at 165200/177408 cells, with identical 680 wall edges and at most about 0.36%
change in actual normal first-layer height. The main 154000-cell recipe remains
unchanged. An optional ninth validation case is being implemented to compare
that pair, with an additional bridge and the original direct medium/domain
comparison all subject to the existing tolerances. No cold-start V4 flow has
launched. Source changes are confined to this reviewed validation extension
and documentation; the prior source archive and all failed gates are preserved.

## V4 source release, 2026-10-01 19:51 UTC

The optional ninth-case implementation passed the full **164-test** software
suite, targeted Ruff checks and OpenCFD v2512 preflight with the candidate
configuration. The independent review found no blocking issue. All default
eight-study descriptors remain equal to their archived V2 counterparts. Tests
also reject cumulative domain/bridge errors that individually pass but exceed
the original direct medium-to-enlarged-domain tolerance.

The new source archive contains 130 files and has SHA-256
`8bc0683ca80638430a30933d024ce92d0d27d8cac27ca2e8c54d5b0a274cc0f1`.
Only README.md, validation.py and test_validation.py differ from the previous
freeze. The release receipt records
configuration hashes, the independent review and the inherited budget. The
absolute deadline remains 2026-10-08 13:53:46 UTC, with 36 hours reserved for
training. No budget extension was made.

Fresh nine-study validation and a separately prepared 24-case matching-mesh
qualification are the next steps. Their outcomes must be reviewed before
production CFD generation. Warm diagnostics remain ineligible for training.

All nine freshly prepared V4 meshes subsequently passed the unchanged policy;
the preparation receipt (`work/uav_validation_v4/preparation_complete.json`)
confirms nine uniform initial states with no solver outputs. The separate V4
qualification has seven fresh 154000-cell meshes and 24 prepared cold cases.
Neither preparation is an accepted CFD result.

The fresh campaign geometry/manifest reproduces all 1920 prior physical states,
120 geometries and 96 groups. The five qualification groups and one associated
augmentation remain exclusively in their original training split. A
prospective data-design decision,
written before qualification CFD, resolves their temporary reservation while
excluding every qualification label. All 512 planned validation/test cases
retain their original membership. No qualification case ID or physical state is
reused in production. The qualification is numerical-feasibility evidence, not
independent model evaluation.

A read-only artifact status snapshot is available with:

```bash
python3 work/uav_run_v4/status.py
```

## Fresh formal V4 launched, 2026-10-01 20:03 UTC

The reviewed formal-only supervisor started at 20:03:15 UTC. The first three
studies (E387 coarse, medium and fine) all recorded solver time 1 with four MPI
ranks. At launch the source freeze, all 298 stable input hashes, original
deadline and cold-state checks passed. Forty inert supervisor checks cover
process ownership, source changes, resource limits, stopping and final gate
recomputation. The parent review and
live formal status identify this run.
The supervisor launches neither the campaign nor model training.

The prepared 24-case V4 qualification independently passed 27 artifact,
engineering and data-separation checks; its 37 mocked runtime guard checks also
pass. See the independent review.
This is preparation evidence only. Actual qualification remains conditional on
a completed formal pass with matching frozen inputs and no surviving formal
processes. Main-campaign mesh screening is proceeding without flow solvers.

## Campaign mesh screen and conditional handoff, 20:15 UTC

Fresh screening passed **118/120** main-grid meshes. GOE276 DaimlerVII and
Profil aile volante extrmit A-Z 2002 failed the unchanged 0.05 minimum face-weight
limit. Both belong to the original training split, with 16 planned states each;
no held-out membership was changed. All failed mesh artifacts and planned rows
were recorded in `work/uav_campaign_v4/mesh_screening.json`.
These are mesh rejections, not aerodynamic-performance rejections.

A separately reviewed relay was armed at 20:13:13 UTC. It waits for a matching
final V4 formal pass and complete formal-process shutdown, then invokes the
existing reviewed 24-case qualification once. It closes on a failed/stopped/stale
formal state or changed inputs. Its 28 inert checks include cancellation during
final verification, exact-once launch and cleanup of owned solver sessions.
The handoff status
currently records waiting; qualification has not started at this timestamp.
No production CFD or campaign-model training has started.

The operator helper defaults to listing only verified live V4 supervisors:

```bash
python3 work/uav_run_v4/stop_owned_run.py
```

To request that the V4 work stop, including queued handoffs:

```bash
python3 work/uav_run_v4/stop_owned_run.py --stop
```

The explicit stop mode uses pinned process handles after verifying each saved
PID, birth identity, executable and exact command. It requests termination of
queued controllers first; the controllers clean up their own CFD/training
sessions. It does not signal unrelated jobs. Eight inert checks and the
parent review passed;
no actual stop was requested during testing. A termination request is not a
confirmation that asynchronous child cleanup has finished.

## Prospective campaign activation rule, 2026-10-01

Before observing any qualification CFD, a separate
activation policy
was declared and independently reviewed. It requires all nine formal studies
and all 24 qualification cases to pass unchanged checks, complete mesh
screening within the existing rejection limit, verified provenance and splits,
no overlapping prior-stage processes, and the original budget. Only then may
a separate controller invoke the existing campaign driver, which retains its
CFD failure-rate, minimum-data, training-device and deadline gates.

This rule allows a bounded CFD-surrogate training pilot; it does not qualify the
full rectangular envelope, verify mission lift, promise 1920 accepted examples,
or establish surrogate quality. Qualification labels stay excluded. A failed
required probe withholds automatic activation and preserves the evidence; it
does not trigger retries or relaxed criteria. The prospective rule supplies the
previously required outcome review without changing the qualification runner.
Controller implementation and review were pending at the policy declaration;
the subsequent launch is recorded below.

## Conditional campaign and training controller launched, 2026-10-01 20:46 UTC

The independent implementation review
and parent review passed.
All 51 work-local inert checks passed, including cancellation before launch,
deadline enforcement, the actual nested training-execution receipt schema,
separate training-session cleanup, unrelated-process exclusion, and verification
of committed checkpoints against the current dataset and held-out test metrics.
Preserved real CFD extraction and small CPU training artifacts were used to
check receipt schemas; no new scientific training result is implied.

The controller started at 20:46:37 UTC, under a sleep inhibitor. A post-launch read-only check verified its
exact command and live identity, alongside the formal supervisor and qualification
relay. It is waiting for formal validation. Production CFD and training remain
unstarted. The frozen controller manifest hash is
`e5d76d0f618f7ed2d22825ceb2e017abdaf6d046eb8d8fdca8432d5df7692f75`.

After all nine formal and all 24 qualification cases pass, it verifies and
archives the evidence, then invokes the existing `scripts/run_campaign.py`
directly with the frozen workflow/training configurations and original absolute
deadline. It does not replay formal validation. Campaign failure-rate and
minimum-data checks still control whether training may begin. Completion
requires actual `best.pt`, `last.pt` and completed held-out `test_metrics.json`,
with matching dataset, normalization and checkpoint provenance.

The week ends at **2026-10-08 13:53:46 UTC**; CFD ends by
October 7 at 01:53:46 UTC, preserving 36 hours for training. A busy GPU is waited
on for at most one hour before the configured four-thread CPU fallback.
Stopping retains existing atomic epoch checkpoints; the trainer does not save
a new mid-epoch checkpoint on termination. Interrupted fitting is reported as
incomplete. The status and explicit-stop commands above cover all three live
controllers and their future owned work.
