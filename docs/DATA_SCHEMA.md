# Dataset schema

## Geometry

`geometry_xy` is a canonical CST-derived point cloud in `(x/c, z/c)`, ordered
from the upper trailing edge to the leading edge and then to the lower trailing
edge. It is independent of the OpenFOAM surface mesh.

`cst_vector` order:

1. upper weights, 8 values;
2. lower weights, 8 values;
3. leading-edge-modification weight;
4. trailing-edge thickness.

## Condition

`condition` is stored in raw model-ready order:

```text
log10(Re), Ma, sin(alpha), cos(alpha), log10(Tu)
```

The train-only mean and standard deviation are in `normalization.json`.

## Surface

The surface coordinates are OpenFOAM boundary-face centres, reduced to `(x,z)`
and normalized by chord. Normals point outward from the body. `ds_over_c` is the
2D segment length divided by chord, obtained from 3D face area divided by the
extrusion span and chord.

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
