# Research plan: CFD-verified airfoil design under a fixed data budget

Planning snapshot: 2026-10-01, with the reference-envelope update of 2026-10-08.
This document proposes experiments and claims to test; it reports no surrogate
accuracy or design improvement. The 178,080-cell mesh family passed all eight
formal validation cases under v2. All 24 follow-up cases reached the former
one-hour production limit on the test host. Version 3 removes that timeout.
Throughput within the shared budget remains unverified. The
[verification report](TEST_REPORT.md#campaign-status) records the evidence.

## Position relative to existing work

Combining CST, OpenFOAM, AB-UPT and an optimizer is not sufficient novelty.
The following primary sources were checked on the date above:

| Work | Established contribution relevant to this project |
| --- | --- |
| [Alkin et al., AB-UPT, 2025](https://arxiv.org/abs/2502.09692v4), [official implementation](https://github.com/Emmi-AI/anchored-branched-universal-physics-transformers) | Geometry/surface/volume branches and anchored decoding already support large CFD fields and inference from CAD geometry. This project adapts the pinned upstream implementation to conditioned 2D sections; it must identify its actual modifications. |
| [Sharpe and Hansman, NeuralFoil, 2025](https://arxiv.org/abs/2503.16323), [official implementation](https://github.com/peterdsharpe/NeuralFoil) | A differentiable airfoil analysis and optimization tool with an XFOIL-trained core, analytical extensions and confidence output. It is a necessary practical baseline, not experimental ground truth. |
| [Bouhlel, He and Martins, 2020](https://mdolab.engin.umich.edu/bibliography/Bouhlel2020) | Gradient-enhanced coefficient networks already support RANS-based airfoil design across geometry and flight conditions. A coefficient-only comparator is essential. |
| [Robledo et al., 2603.17057v2, 2026](https://arxiv.org/abs/2603.17057v2) | Active Gaussian-process transfer from XFOIL to RANS is embedded in a CST genetic optimization, with mandatory CFD checks of elites. Its demonstration uses two incidence conditions at Re = 6 million. Multi-condition optimization and adaptive CFD verification are already established. |
| [Paischer et al., 2511.21474v2, 2026 revision](https://arxiv.org/abs/2511.21474v2) | This is a **3D transonic-wing** field dataset and surrogate benchmark, including AB-UPT and geometry/inflow generalization. It is not a low-Re 2D airfoil optimization study. AB-UPT aerodynamic Pareto prediction is already demonstrated there. |
| [AirfRANS, corrected arXiv version](https://arxiv.org/abs/2212.07564v3); [UniFoil](https://arxiv.org/abs/2505.21124v4) | AirfRANS already benchmarks 2D RANS field/force prediction and condition extrapolation. UniFoil already includes extensive transitional and fully turbulent data, using SA and an e^N transition approach. Neither may be silently pooled with SSTLM labels. |

The research opportunity is an experimentally testable improvement in **verified
design quality per CFD budget**, with transparent limits. No claim of being the
first conditional airfoil surrogate, transition dataset, or neural optimizer is
justified by this review. A broader literature review remains necessary before
making a publication priority claim.

A first CPU-only baseline now reinforces this framing. NeuralFoil 0.3.3
(`xxxlarge`, predeclared Ncrit 9) on the exact canonical E387 CST shape predicts
Cl/Cd 0.82148/0.009651 at Re 300289, alpha 4 degrees, versus measured
0.817/0.0105. At Re 500094, alpha 4.02 degrees, it predicts
0.82347/0.007660 versus measured 0.833/0.0084. Ncrit 8/10 sensitivity is recorded
without fitting either reference row or mapping Ncrit to RANS Tu. A single
six-case vectorized call took 6.82 ms, excluding imports; this is not a repeated
throughput benchmark. These two points do not establish broad accuracy, but
they rule out assuming that an expensive field-learning pipeline automatically
improves coefficient prediction. The December reproduction
records the predictions, input geometry and package versions. The historical
timing comes from the earlier V2 experiment.

## Hypothesis and mission objective

Primary hypothesis: at the same accepted RANS training budget, a conditioned
AB-UPT trained on surface and volume fields plus integrated-force loss selects
lower-drag, feasible airfoils on unseen families more reliably than a
coefficient-only network. Test design ranking, independent-CFD objective error
and lift-constraint violations; lower field error alone does not establish this
hypothesis. The hypothesis is rejected if the advantage disappears under equal
data, tuning and verification budgets. Any claimed drag benefit must exceed the
measured numerical uncertainty.

Use a section mission objective at **target lift**, with incidence solved for
each candidate, rather than rewarding a shape for changing lift at fixed alpha.
For fixed chord, atmosphere and mission speeds, define the profile-energy proxy
per unit span:

$$
J(g)=\sum_k \Delta t_k\,q_k V_k c\,
\max_{Tu\in\mathcal T} C_D(g,Re_k,\alpha_{k,Tu},Tu),\qquad
C_L(g,Re_k,\alpha_{k,Tu},Tu)=C_{L,k}^{*}.
$$

Here `q = rho V²/2`, and target section lift is supplied by the aircraft loading
model. A concrete proposed physical UAV pilot uses a 0.30 m chord, sea-level atmosphere and
a constant section lift of 24.5166 N/m. This corresponds to an illustrative
4 kg aircraft with 0.48 m² reference wing area (81.7221 N/m² wing loading),
using uniform loading only to define the section task. It is not a completed
aircraft design or a finite-wing prediction.

The CFD campaign now uses a **1 m reference chord** for convenience. The physical
mission example below retains its 0.30 m aircraft chord: map each mission state
to CFD by Reynolds number, incidence and dimensionless turbulence conditions,
not by copying its dimensional speed into the 1 m case. This does not prescribe
a 1 m chord for the eventual UAV. At the same reference atmosphere, the listed
15/22/32 m/s mission speeds correspond to 4.5/6.6/9.6 m/s in the 1 m CFD cases.

| Proposed phase | Duration | Speed | Reynolds number | Target section Cl |
| --- | --- | --- | --- | --- |
| Loiter | 45 min | 15 m/s | 308,071 | 0.5930 |
| Cruise | 10 min | 22 m/s | 451,837 | 0.2757 |
| Dash | 5 min | 32 m/s | 657,217 | 0.1303 |

These values use `rho = 101325 / (287.05 × 288.15)` and the configured
Sutherland viscosity, with `Cl* = 81.7221 / q`. All three states lie inside
the proposed training envelope. Use nominal inlet Tu = 0.003 and sensitivity
scenarios {0.001, 0.003, 0.005}; record local turbulence decay separately.
The phase choices are research assumptions, not measured mission requirements.
Freeze mission times, loads, Tu scenarios and moment limits before
optimization; compare a nominal-Tu objective with the robust form above. An
unreachable target within alpha −4° to 10° is infeasible. Enforce thickness,
camber, smoothness, trailing-edge and pitching-moment constraints equally for
every optimizer. This 2D proxy excludes induced drag, trim drag, propulsion and
vehicle mass; it cannot establish whole-aircraft endurance improvement.

## Data, controls and evaluation

The current [UAV configuration](../config/workflow.uav.yaml) targets Re
`1.5e5–1.5e6` with logarithmic sampling, alpha `−4–10°`, Tu `0.001–0.005`,
and a **1 m reference CFD chord** at `101325 Pa` and `288.15 K`.
Speed is derived as approximately `2.19–21.91 m/s`, with passive Mach metadata
`0.00644–0.06439` (guard interval `[0.005, 0.08]`). The turbulence length scale
remains `0.01c`, now `0.01 m`. The campaign and validation use new roots
`work/uav_campaign_c1m_178k_w20_v3` and `work/uav_validation_c1m_178k_w20_v3`. Earlier studies
failed at positive incidence or reached a solver time limit. The latest
adjustment redistributes the wake cells to narrow the first wake interval.
The current mesh study keeps 140 wall-normal layers on the coarse and medium
grids and increases all counts by a factor of 1.4 on the fine grid.
Validation mesh sizing follows the new maximum Re,
while the experimental benchmark chord and test conditions remain unchanged.

The historical V4 envelope and numerical settings remain in
[TEST_REPORT.md](TEST_REPORT.md). Mach is passive metadata for incompressible
labels. Solver family, turbulence model, units and numerical settings must be
frozen with the CFD gate; diagnostic model comparisons do not authorize changing
dataset fidelity. The operational path and scoped provenance rules are in
[running guide](RUNNING.md).

There are 120 prepared geometries in 96 parent/near-duplicate groups and 1,920
planned cases, not 1,920 accepted labels. Keep every parent and its augmentations
in one split. The existing group split is not automatically a semantic family
holdout: create a separate, preregistered family-held-out experiment, using known
lineages or shape clusters, before fitting that experiment. Remove pilot-reference
shapes and near-duplicates from its training set if they will serve as an
independent accuracy benchmark. Fit normalization and bounds on training only.

Use nested training budgets of 25%, 50% and 100% of the accepted training pool,
with fixed validation/test sets and family-balanced subsampling. Report actual
accepted geometry/condition counts, attempted solves, failures and CPU-hours at
each budget. Failed cases are missing coverage, never zero labels. The configured
pilot floor is 400 accepted cases and six groups per split. Training requires
at least 76 of 84 joint bins, plus at least four operating conditions on one
shape in each of 48 training, eight validation and six test groups. These
engineering choices still require a separate publication sample-size analysis.

Report joint Re/incidence/Tu coverage as well as marginal ranges. A read-only
audit of the planned manifest shows why: removing its 64 low-Re/high-incidence
cases (`Re < 300000`, `alpha >= 8°`) leaves the minimum and maximum of every
reported condition unchanged, with all 96 geometry groups still present. This
is a hypothetical failure pattern, not an observed campaign result. Accepted-only
test errors estimate accuracy conditional on solver acceptance; unsupported
condition regions must remain explicit. The 16 conditions per geometry form a
sparse three-dimensional design, not a resolved polar for each airfoil.

The actual hash split also has morphology imbalance: median thickness is about
10.00% chord in training and 14.53% in test. Its 11 test groups must remain fixed
for this pilot, with group-level uncertainty and error stratification reported;
do not recast this split as a curated aerodynamic-family benchmark.

| Comparison | Fair comparison or ablation |
| --- | --- |
| NeuralFoil and, where feasible, XFOIL | Same actual closed/CST geometry and target-lift task; record model/version, confidence, transition assumptions and failures. Do not equate Ncrit to RANS Tu without a justified calibration and sensitivity study. |
| Coefficient MLP and small GP | Same CST/condition inputs, accepted RANS labels, splits and tuning budget; predict Cl/Cd/Cm directly. |
| NeuralFoil + RANS residual GP | Optional stronger multifidelity baseline; disclose external pretraining and separate incremental from total data cost. This is proposed, not implemented. |
| Conditioned AB-UPT | Full field objective versus coefficient-loss weight zero; remove volume supervision; compare shared condition learning with condition-specific models only where sample budgets permit. Report parameter and training-cost differences. |
| Optimization policy | Same starts, feasible geometry bounds, stopping rules and CFD verification allowance; compare single-point versus mission objectives and nominal versus Tu-robust objectives. |

For the paper, use at least three training seeds and paired optimization starts
when compute permits. Report uncertainty over held-out geometry groups, not
millions of correlated mesh points. Include field RMSE/relative L2, absolute
Cl/Cd/Cm error, worst-case force errors, mission ranking and feasibility, plus
latency, peak memory, GPU-hours and total CFD cost. Publish error by Re, incidence,
Tu and shape family. Query-sampling error must be checked before treating sampled
volume metrics as full-field metrics. Keep the final test set sealed during
hyperparameter selection; repeated planned training pauses must not expose it.

## Independent verification and compute boundary

For every method, verify an equal, predeclared number of finalists and baseline
shapes with fresh CFD runs on independently refined meshes, resolving incidence
again to the same target lift. Check domain sensitivity, convergence, force
integration, y+ and Tu sensitivity; retain the raw evidence. These runs must not
feed the claimed held-out result. Any later active-learning update creates a new
training round with a separate final audit set. A second solver or experimental
comparison probes model-form error; repeating the same RANS closure only tests
consistency with that closure. Do not loosen pilot thresholds after seeing results.

The authorized first campaign is bounded to 168 hours with a 36-hour training
reserve, three concurrent four-rank CFD cases, and one RTX 4080 SUPER with 16 GB.
Current training uses the original 192-wide AB-UPT blocks, batch one, gradient
accumulation/checkpointing and sampled volume queries, at most 100 epochs with
validation early stopping. GPU availability and throughput are not guaranteed;
other users' processes are not terminated. The historical V4 work-local controller
allowed at most one hour waiting for a busy GPU before falling back to four CPU
threads within the same deadline. The supported integrated entry point uses the
training configuration's device and fails when that device is unavailable.
A short synthetic benchmark of the actual model measured about 0.56 seconds per
training microstep on four CPU threads, excluding data loading and checkpoint
overhead; this is a planning estimate, not campaign training throughput. The week funds a feasibility pilot,
not every baseline, seed, optimization loop or new verification solve above.
Schedule the publication experiment only after measuring accepted-data yield,
memory and training time, with an explicit additional compute budget.

Keep the first paper scoped to validated **2D section design**. A later 3D study
requires wing geometry, spanwise loading, induced drag, trim and new mesh/solver
validation; it cannot be inferred from section optimization or from a 2D-trained
checkpoint. Release the frozen protocol, split definitions, rejection coverage,
data provenance and reproducible comparisons even if field learning does not
outperform the simpler baselines.
