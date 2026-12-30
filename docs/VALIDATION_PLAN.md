# Validation plan

This document separates the current engineering pilot from the broader
publication validation roadmap. The proposed hypothesis, baselines and mission
objective are in [RESEARCH_PLAN.md](RESEARCH_PLAN.md). See
[TEST_REPORT.md](TEST_REPORT.md) for measured results and the current decision.

The executable gate in [validation.py](../src/ao_abupt/validation.py) has eight
prescribed cases: E387 coarse/medium/fine meshes, an enlarged domain, a second
Reynolds number, a Tu sensitivity case, and NACA 0012 at zero and positive
incidence. Every case requires passing QC and extraction. Required absolute
medium/fine and domain changes are Cl ≤ 0.01, Cd ≤ 0.0005 and Cm ≤ 0.002;
E387 reference errors are Cl ≤ 0.05 and Cd ≤ 0.002. NACA zero incidence requires
|Cl| ≤ 0.005 and |Cm| ≤ 0.002, and positive incidence requires positive lift.
Coarse-grid and Tu coefficient differences are informational, but their cases
must still pass QC. These are predeclared engineering tolerances, not estimates
of experimental uncertainty. Passing permits the bounded pilot campaign only
for matching `cfd_source_sha256`, active merged configuration and reference-data
hashes; it does not validate the full envelope. Training implementation identity
is separate, and archival source snapshots do not control CFD admission.

The current [workflow](../config/workflow.uav.yaml) uses a 1 m reference chord,
Re 150,000–1,500,000 and fresh `*_c1m_178k_w20_v3` roots. First-cell sizing uses that
maximum Re. The experimental chord remains 0.3048 m. The 84,000-cell study
failed NACA 0012 at +4°. The 148,400-cell study exhausted the fine-grid
clock. Continuing from saved fields in a separate diagnostic also showed
excessive medium-to-fine lift and moment differences. Increasing
the surface and wake counts by 20% resolved the E387 comparison. The
178,080-cell grid with wake grading 10 then failed NACA 0012 at +4°.
The current study changes the wake grading to 20, preserving all surface
coordinates and the standard cell count. All eight cases must run from
uniform fields. The first attempt at grading 20 was stopped to correct
surface side labels and traversal. The replacement study
used the same inputs and criteria. It [passed all required comparisons](results/pilot-v2.csv).
That decision applies to the v2 configuration. The change to production
timeouts requires a fresh v3 validation run.

The grid series uses 124,880, 178,080 and 348,880 cells. The coarse
mesh uses 70% of the surface and wake counts. The optional
`validation.coarse_min_radial_cells` keeps the 140 layers of the medium grid
instead of scaling to 98. Only this coarse case uses the floor. Omitting it
restores the original count scaling. The plan, gate and case metadata record
the nonuniform refinement. The required medium-to-fine comparison still
refines all counts by 1.4. A single refinement ratio cannot describe the
three grids. Do not use them for Richardson extrapolation.

All flow cases retain the 48,000-iteration limit. The validation cap is
7,200 seconds. The 1.4× grids get 14,400 seconds because the cell count
almost doubles. The optional `validation.refined_case_timeout_seconds` defaults
to the ordinary validation cap. Both values are part of the study identity.
An enlarged domain alone does not change the time cap. Production uses
`solver.case_timeout_seconds: null`, so only the shared CFD deadline
limits the wall time of a production solve.

[Independent verification](EXPERIMENTS.md) provides a separate protocol for
fixed-Reynolds-number sweeps and finalist checks. Its labels stay outside training.

### Prospective checks for the current grid

The frozen v2 protocol specified [24 additional cases](results/timing-v2.csv)
on seven meshes. These cold starts followed a verified pass of the eight-case
v2 study. The protocol used the former production cap of 3,600 seconds,
four MPI ranks per case and at most three simultaneous solves.

The protocol introduction listed the earlier grading of 10. The workflow,
formal plan and all seven prepared grids used grading 20. The results reader
checked both wake blocks, the native mesh files and the grid used by each case.

- Each of five training geometry groups contributes three mission conditions.
  NeuralFoil proposes incidence before CFD. An unreachable lift target instead
  produces a boundary probe, which cannot demonstrate target-lift feasibility.
- Three NACA 0012 controls and one E387 control use the 1 m reference chord.
  All 15 mission proposals and all four controls must pass QC and extraction
  for the limited numerical feasibility check.
- Five further probes exercise extremes of the envelope. Report each result
  separately. Report achieved lift and its error separately from convergence.

The probes stay outside model fitting. Their outcome informs scientific review
of the campaign scope. The integrated driver checks the eight-case gate only.

The [completed study](results/timing-v2.csv)
accepted **0 of 19 required cases** and **0 of five additional probes**.
All 24 hit the time limit on this workstation. The
[solver diagnostics](results/README.md#timing-study)
show how far each run got. The tested schedule cannot support a production
launch. The lift errors remain unknown.

### Historical matched-domain candidate

The historical refined candidate in
`work/uav_candidate_154k_domain_pair/workflow.yaml`
explicitly adds a ninth study with `validation.domain_surface_le_cells: 140`.
Its main mesh has LE100/TE200/wake250/radial140 (154000 cells). Enlarging that
domain with the same LE100 topology failed the unchanged face-weight check.
The repaired domain and a new original-domain baseline both use LE140/G20,
giving 177408 and 165200 cells respectively. Their 680 wall edges are identical;
measured first-layer normal heights differ by at most approximately 0.36%.
This is an approximately matched inner grid, not identical volume discretization.

All nine studies must pass original QC and extraction. The medium-to-paired-
baseline bridge, paired-baseline-to-domain comparison and direct medium-to-domain
comparison each retain the original absolute Cl/Cd/Cm limits. The direct check
prevents two individually acceptable changes from doubling the original overall
bound. Experimental, symmetry and medium/fine checks retain their thresholds.
The failed eight-case V2 gate and rejected mesh preparations remain archived.

The candidate also requires prospective numerical feasibility checks across
additional geometry groups at NeuralFoil-proposed section states. Such probes
measure CFD robustness and target-lift mismatch; they cannot establish the full
rectangular envelope or actual mission feasibility. They must use the selected
mesh/solver recipe and their protocol must be frozen before observing their CFD
outcomes. A passed warm-start diagnostic is not a production label or a
substitute for these cold-start studies.

Sections A–F below describe the **longer publication roadmap**, not additional
automated checks already performed by the eight-case driver. For the current
fixed-atmosphere low-speed envelope, Reynolds number determines Mach; independent
Mach sweeps and compressibility validation belong to a separately defined future
dataset. Broader geometry/condition studies and independent optimized-shape CFD
need additional resources beyond the initial one-week pilot budget.

## A. Geometry and parameterization

- Parse each source DAT and write a preview of the normalized contour.
- Require positive thickness at all interior chord stations.
- Record maximum thickness, its location, camber, leading-edge radius proxy,
  trailing-edge treatment, and CST reconstruction RMSE.
- Cluster CST vectors and inspect near-duplicates before assigning splits.
- Keep original and CFD-modified geometry hashes; do not label a closed-TE CFD
  shape with the original blunt-TE metadata.

## B. Mesh studies

Use at least five representative geometries: symmetric, highly cambered, thin,
thick, and a synthetic boundary case. For each, test low/high Reynolds number,
low/high Mach number, and attached/near-separation incidence.

Vary independently:

- surface cells;
- first-cell height and y-plus;
- radial cells and expansion ratio;
- wake cells;
- domain radius and downstream extent.

Convergence quantities:

- Cl, Cd, Cm;
- upper/lower Cp distributions;
- wall shear and transition onset;
- separation/reattachment locations;
- maximum and distribution of y-plus.

Do not accept a mesh based only on lift. Drag and transition are typically more
sensitive and are central to the optimization objective.

## C. Solver/model studies

Compare at least:

- kOmegaSST, fully turbulent;
- kOmegaSSTLM, transitional;
- a validated laminar setup at very low Re where appropriate;
- URANS for force histories that remain non-stationary.

The model type, transition inputs, and time averaging must be explicit dataset
features. Do not merge targets from different fidelity definitions without a
fidelity label or a deliberate multifidelity model.

## D. Reference cases

At minimum:

- NACA 0012 over a lift-curve and drag-polar range;
- NACA 2412/4412 for camber effects;
- multiple UIUC airfoils with experimental polars at matching Re, Mach, and
  turbulence/transition conditions;
- a compressibility case near the upper Mach limit.

Compare coefficients and distributions, not only scalar Cl/Cd.

## E. Automated case acceptance

A case is accepted only when:

- mesh checks pass;
- no fatal solver error occurs;
- force histories have sufficient duration;
- Cl and Cd variation in the final window is below limits;
- Cd is positive;
- final VTK fields exist and are finite;
- y-plus is within the selected turbulence-model strategy;
- surface integration reproduces forceCoeffs within tolerance.

Record rejected cases in the manifest. Never replace failed results with zeros.

## F. Surrogate validation

- Split by airfoil geometry before any condition sampling.
- Add a family-holdout test: e.g. selected NACA families or UIUC classes.
- Add envelope-corner tests not used in training.
- Report relative field errors, absolute Cl/Cd/Cm errors, Cl/Cd objective error,
  and error as a function of Re, Ma, alpha, thickness, and camber.
- Run independent CFD on surrogate-optimized geometries; optimizers aggressively
  exploit extrapolation and small predicted-drag errors.
