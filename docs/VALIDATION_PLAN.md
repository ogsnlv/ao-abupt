# Validation plan

This document separates the current engineering pilot from the broader
publication validation roadmap. The proposed hypothesis, baselines and mission
objective are in [RESEARCH_PLAN.md](RESEARCH_PLAN.md); current measured evidence
is in [TEST_REPORT.md](TEST_REPORT.md). Neither document claims completed training
on an accepted CFD campaign or a passed formal pilot gate.

The executable gate in [validation.py](../src/aerofoam_upt/validation.py) has eight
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

The current [workflow](../config/workflow.uav.yaml) uses reference chord `1 m`
and Re `150000–1500000`, with fresh `*_c1m` roots. Validation first-cell sizing
follows its maximum Re; experimental reference chord `0.3048 m`, benchmark
states and acceptance limits remain unchanged. Fresh mesh screening, formal
validation and prospective qualification matched to this envelope are required;
the historical results below do not qualify it.

The historical refined candidate in
[work/uav_candidate_154k_domain_pair/workflow.yaml](../work/uav_candidate_154k_domain_pair/workflow.yaml)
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
