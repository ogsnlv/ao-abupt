# Current workflow structure

The integrated workflow has two major phases: first it validates the CFD method;
only then does it generate the 120-airfoil production campaign.

```text
CFD validation gate
        ↓ pass
Prepare 120 geometries
        ↓
Assign geometry-held-out splits
        ↓
Generate 16 conditions per geometry
        ↓
Build one reusable mesh per geometry
        ↓
Run up to 1,920 CFD cases
        ↓
QC → extract accepted cases → discard failed cases
        ↓
Pack dataset and fit train-only normalization
        ↓
Train AB-UPT → validate → test
```

## 1. Validate the CFD setup

Before the 120-airfoil campaign starts, the pipeline runs a separate validation
program using E387 and NACA 0012:

- E387 coarse, medium, and fine grids;
- E387 enlarged-domain comparison;
- two experimental E387 operating points;
- turbulence-intensity sensitivity;
- NACA 0012 at 0° and +4°.

These are separate validation geometries and do not become training samples. The
production campaign starts only if all required validation checks pass:

- solver and extraction QC;
- mesh-convergence tolerances;
- domain-size sensitivity;
- agreement with E387 experimental coefficients;
- NACA 0012 symmetry at 0°;
- positive lift at +4°.

The resulting gate is tied to the workflow configuration, CFD implementation,
and reference files.

## 2. Prepare 120 production geometries

The campaign reads the 96 pinned source airfoils and verifies their hashes. For
every source airfoil it:

1. Parses and normalizes the contour.
2. Checks thickness, camber, topology, and CST-fit quality.
3. Fits the configured CST representation.
4. Reconstructs a sharp-trailing-edge CST contour.
5. Screens that reconstructed contour again.
6. Stores geometry, CST parameters, metadata, and provenance.

It then selects 25% of the 96 parents and generates one small CST perturbation
for each:

```text
96 original geometries
+ 24 CST variants
= 120 geometries
```

The variants are not independent families; they remain linked to their parent.

## 3. Group and split geometries

The workflow joins:

- each augmented geometry with its parent;
- explicitly related geometries;
- near-duplicate contours.

This produces 96 leakage-control groups. Entire groups are assigned to one
split, so closely related airfoils cannot appear in both training and testing.

The current planned allocation is:

| Split | Groups | Geometries | Planned cases |
| --- | ---: | ---: | ---: |
| Train | 72 | 88 | 1,408 |
| Validation | 13 | 18 | 288 |
| Test | 11 | 14 | 224 |
| Total | 96 | 120 | 1,920 |

These splits are for neural-network evaluation, not the earlier CFD-validation
gate.

## 4. Generate 16 operating points per airfoil

Each geometry receives 16 deterministic Sobol-sampled conditions:

- Reynolds number: 150,000–1,500,000, logarithmic;
- incidence: −4°–10°;
- turbulence intensity: 0.1%–0.5%, logarithmic.

Thus:

```text
120 geometries × 16 conditions = 1,920 planned CFD cases
```

Reynolds number, incidence, and turbulence intensity are sampled. Speed and
Mach are derived from Reynolds number using the fixed atmosphere and 1 m
reference chord; Mach is not an independent CFD input.

Each condition receives a stable case ID derived from its geometry and
operating state.

## 5. Build one mesh per geometry

The workflow builds one OpenFOAM mesh for each of the 120 geometries, not one
mesh per operating condition. That mesh is reused for all 16 conditions:

```text
Airfoil A → one mesh → conditions A0 … A15
Airfoil B → one mesh → conditions B0 … B15
…
```

This reduces cost because geometry controls the mesh, while Reynolds number,
incidence, and turbulence intensity change boundary conditions and fluid
parameters.

If a mesh fails, every pending case for that geometry is marked `mesh_failed`.
The campaign stops completely if the mesh-failure fraction exceeds its limit.
The current report records 118 of 120 geometries passing mesh screening, with
two excluded.

## 6. Schedule CFD cases

After meshing, cases are ordered primarily by `condition_index`, then by a
deterministic shuffled geometry key. The scheduler approximately does:

```text
condition 0 across many geometries
condition 1 across many geometries
condition 2 across many geometries
…
```

It does not finish all 16 cases of the first airfoil before moving to the next.
This provides broader geometry and split coverage if the deadline stops the
campaign early.

The campaign runs at most three simultaneous cases with four MPI ranks per
case, for up to 12 OpenFOAM ranks in normal operation. Each case uses
`simpleFoam` with SST-LM and a maximum wall-time and iteration budget.

## 7. Quality-control every CFD result

Completing `simpleFoam` is insufficient. Each case must also pass checks for:

- solver return code and completion;
- configured residual thresholds;
- lift and drag history stability;
- finite coefficients and fields;
- maximum wall y+;
- force and field time consistency;
- extracted surface-force agreement with `forceCoeffs`;
- correct solver family, turbulence model, and units.

A failed case is not converted into a zero-valued sample. It is marked failed
and excluded.

The campaign stops early if:

- six cases fail consecutively;
- after at least 30 attempts, the failure fraction exceeds 30%;
- the deadline is reached;
- fewer than 35 GB remain free;
- it receives SIGINT or SIGTERM.

Interrupted cases can be resumed without restarting accepted cases.

## 8. Extract accepted cases

For a QC-passing case, the workflow creates one verified `.npz` sample
containing:

- CST geometry parameters;
- operating-condition vector;
- surface positions, pressure coefficient, and wall shear;
- volume positions, pressure, velocity, and vorticity;
- Cl, Cd, and Cm;
- split and geometry-group identity;
- turbulence model, solver family, conventions, and units;
- QC acceptance status.

Volume data are reduced to at most 30,000 points using a mixture of near-surface,
wake, and global/random samples.

After the `.npz` is written, reopened, checked, and hashed, bulky reproducible
OpenFOAM outputs can be removed. Logs, dictionaries, QC evidence, force
histories, and extracted data are retained.

## 9. Decide whether training is allowed

The campaign does not require all 1,920 cases to succeed. It trains on the
accepted subset, but only if:

- at least 100 accepted samples exist;
- train, validation, and test each contain at least three independent geometry
  groups;
- the overall failure-rate gate passes;
- CFD code, active configuration, references, training code, and training
  configuration have not changed unexpectedly.

The 36-hour training reserve stops new CFD submissions before the overall
deadline so the GPU-training phase has time to run.

## 10. Pack the dataset

Only cases with status `extracted` enter the dataset. Packing verifies:

- no duplicated case IDs;
- no geometry crosses splits;
- no related geometry group crosses splits;
- result files still match their recorded hashes;
- all samples use the same solver and turbulence fidelity.

Normalization statistics are fitted using the training split only. Validation
and test cases never influence normalization.

## 11. Train AB-UPT

The model receives:

- the CST airfoil representation;
- log10(Re);
- derived Mach;
- sin(alpha) and cos(alpha);
- log10(Tu);
- sampled geometry, surface, and volume points.

It predicts:

- surface pressure coefficient;
- surface shear components;
- volume pressure;
- volume velocity;
- volume vorticity;
- indirectly, integrated aerodynamic coefficients.

Training runs for up to 100 epochs with early stopping. It saves resumable
`last.pt` and best-validation `best.pt` checkpoints, including optimizer,
scheduler, random state, configuration identity, dataset identity, and
training-source identity.

The validation split selects the best checkpoint. The held-out test split
provides the final evaluation. Because splitting is by geometry group, the test
measures generalization to unseen shapes rather than unseen conditions on
familiar shapes.

The most important count distinction is:

```text
1,920 planned CFD cases
≠ 1,920 guaranteed CFD successes
≠ 1,920 guaranteed training samples
```

Only QC-passing, successfully extracted cases become labels.
