# Dataset schema v3

Each NPZ carries scalar strings `case_id`, `airfoil_id`, `geometry_group`,
`geometry_sha256` and `split`. These must match `index.csv`. Case IDs remain
strings even when they contain only digits. Geometry hashes use the canonical
contour rounded to ten decimal places and serialized as little-endian float64.
For query sampling, the generated 20-character lowercase hexadecimal case IDs
retain the original seed calculation. Other IDs use a stable hash of the entire
string. The training seed and epoch also affect the sample.
The loader rejects repeated sample hashes or paths, split leakage by geometry,
group or supplied family, and disagreement with the original extraction hash.
Regenerate earlier samples from retained, verified CFD evidence before training.
Changing a version tag alone cannot supply the missing identities.

Packing and training verify coefficients against the final CFD snapshot metadata
and require a scalar true boolean QC flag. The checkpoint fingerprint includes
sample digests, identities, all physical conditions, coefficients and schema.
The schema records the operating envelope, CST settings and pilot coverage
requirements. Training recomputes coverage and normalization from the index.

## Geometry

`geometry_xy` is a canonical CST-derived point cloud in `(x/c, z/c)`, ordered
from the upper trailing edge to the leading edge and then to the lower trailing
edge. It is independent of the OpenFOAM surface mesh. Extraction preserves
float64 contour coordinates for digest verification. The model receives float32.

`cst_vector` order:

1. upper weights, 8 values;
2. lower weights, 8 values;
3. leading-edge-modification weight;
4. trailing-edge thickness.

## Condition

`physical_condition` stores float64 Reynolds number, passive Mach, angle in
degrees and inlet turbulence intensity as a fraction. Each value must match the
index. The corresponding float32 model input `condition` has five components.

```text
log10(Re), Ma, sin(alpha), cos(alpha), log10(Tu)
```

The train-only mean and standard deviation are in `normalization.json`.

## Surface

The surface coordinates are OpenFOAM boundary-face centres, reduced to `(x,z)`
and normalized by chord. Normals point outward from the body. `ds_over_c` is the
2D segment length divided by chord, obtained from 3D face area divided by the
extrusion span and chord.

The extractor writes `surface_is_upper` as a binary flag per face. It computes
the local camber from the straight segments of the meshed contour. Near the
nose these can differ from the continuous CST curve. Faces run from the upper
trailing edge to the leading edge in decreasing x, then along the lower side
in increasing x. Pressure, traction, normals, integration weights and y+ follow
the same permutation. Packing and training check any stored flags against
the contour, the sign of each outward normal’s z component and face order.
Re-extract older misordered samples from their original fields.

```text
Cp       = (p - p_inf) / q_inf
Ctau     = body traction / q_inf
q_inf    = 0.5 rho_inf U_inf^2
```

## Volume

Volume coordinates are cell centres. The point cloud is cropped and stratified
before storage, with near-surface, wake, and general-domain components.

```text
Cp
Ux/U_inf, Uz/U_inf
omega_y*c/U_inf
```

The turbulence specific-dissipation field `omega` is not the same quantity as
the spanwise vorticity `omega_y`.

## Coefficients

`coefficients = [Cl, Cd, Cm]` comes from OpenFOAM `forceCoeffs`. The moment is
about quarter chord and the spanwise y-axis. `integrated_coefficients = [Cl,Cd]`
is reconstructed from the stored surface fields for extraction validation.

## Anchor/query policy

Training uses canonical CST surface anchors and mesh-independent volume anchors.
OpenFOAM surface-face and volume-cell positions are query locations carrying
ground-truth labels. No loss is applied to anchor outputs. This permits the same
anchor construction to be used for a new CST vector without a CFD mesh.
