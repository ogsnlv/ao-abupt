# Changes from the supplied `model.py`

The included `model_2d_conditioned.py` makes four targeted changes:

1. The geometry, surface, and volume coordinates are two-dimensional `(x/c, z/c)`.
2. Surface output is `[Cp, Ctau_x, Ctau_z]`; volume output is
   `[Cp, Ux/Uinf, Uz/Uinf, omega_y*c/Uinf]`.
3. The five operating-condition features
   `[log10(Re), Ma, sin(alpha), cos(alpha), log10(Tu)]` are embedded by an MLP and
   added to both physics branches.
4. The hard-coded three-dimensional volume slices are replaced by 2D slices.

The CST vector remains the external design representation. It is converted to a
canonical geometry point cloud before the geometry encoder. This keeps the optimizer
low-dimensional without discarding AB-UPT's geometry branch.

The original AB-UPT attention, pooling, block and position-embedding modules are
vendored in `_vendor/modules` from Emmi AI commit
`2211068fd58600c52ed38de692f020e2d2b7c987`. Only their import namespace was changed;
`_vendor/PROVENANCE.json` records hashes of every original source file. The source
is subject to the included Emmi AI Non-Production License and attribution Notice,
not the workflow's GPL license.

The adaptation also disables the upstream positive-coordinate assertion because
signed chord coordinates include the lower surface and upstream farfield. The
same continuous sin/cos and RoPE formulas remain in use. Optional activation
checkpointing recomputes blocks in backward to reduce GPU memory.

## Training

`scripts/train_model.py --config config/training.uav.yaml` trains the actual
conditioned AB-UPT. It requires nonempty train, validation and test splits with
no airfoil shared between splits. CFD extraction must first pass QC. Datasets
without the `positive_alpha_positive_z_v1` flow convention are rejected; old
cases must be regenerated, not relabeled. Positive alpha means flow in
`(cos(alpha), +sin(alpha))`, and lift points in `(-sin(alpha), cos(alpha))`.
Schema and each sample must also agree on solver family, turbulence model, pressure units and wall
shear units. Compressible and incompressible labels cannot be combined. The
checkpoint records this fidelity explicitly. For incompressible CFD, the retained
Mach feature is passive metadata derived from Reynolds number and the fixed
atmosphere; it does not represent independent compressibility physics.

Normalization is recomputed exclusively from training samples and saved in the
run directory and checkpoints. The loss supervises normalized fields at CFD
query points. Optional Cl/Cd loss integrates denormalized surface outputs over
the full surface; it rejects surface subsampling. Anchor points remain derived
from CAD and spatial sampling and do not carry CFD labels.

The RTX 4080 SUPER configuration uses batch size one, BF16, gradient accumulation,
activation checkpointing, 256 volume anchors and 1,024 training volume queries.
These are initial memory settings, not a measured throughput or fit guarantee.
Validation/test use a fixed seed and up to 4,096 volume queries per case. Reported
field RMSE/relative L2 therefore measure that reproducible volume sample, while
Cl/Cd use the full surface. The supplied weights are research starting values.

Validation loss selects `best.pt`; the held-out test split is evaluated only when
training reaches the epoch limit or naturally stops for a validation plateau.
The UAV profile permits at most 100 epochs, with patience 20 and minimum 20
epochs. The no-improvement counter is checkpointed, so planned pauses and resume
do not reset patience. Planned pauses do not evaluate test, and resuming a
finished run returns its saved test metrics. `metrics.jsonl` contains epoch metrics,
`test_metrics.json` final held-out metrics. Checkpoints retain the architecture,
upstream version, convention, moments, optimizer, scheduler, mixed-precision
scaler and RNG states. `--resume <run>/last.pt` resumes at an epoch boundary;
mathematical configuration, dataset identity and `training_source_sha256` must
match in both `last.pt` and adjacent `best.pt`. Schema-3 checkpoints record the
training implementation and configuration hashes; older checkpoints require a
new output root and retraining. `--epochs-this-run N`
allows a planned pause, and `--validate-only` checks the input without fitting.
Load checkpoints only from trusted sources because PyTorch serialization uses
pickle. Seeding controls sampling and initialization; CUDA/PyG reduction order
can still differ across hardware/software.

## Differentiable optimization geometry

`cst_torch.py` maps the canonical 18-parameter vector to the exact point ordering
used by the CFD dataset. Its `surface_segments()` method also returns differentiable
midpoints, body-outward normals, and `ds/c`, allowing gradients from integrated
Cl/Cd objectives to propagate to the CST coefficients.

## Optimization example

`optimization_example.py` evaluates a discrete Re/Ma/alpha envelope, integrates
predicted surface fields into Cl and Cd, and propagates gradients to the CST
vector. It clips the design to the CST range observed in the training split and
keeps the trailing edge sharp. The included geometric penalties are illustrative;
a production design requires application-specific thickness, curvature, and
structural constraints.
