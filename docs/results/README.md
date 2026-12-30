# CFD results included with the source

These tables summarize the December 2026 **v2** study on the 178,080-cell
grid family with wake grading 20. The current **v3** workflow needs a new
validation pass. These tables cannot authorize a campaign or supply training
labels. The [verification report](../TEST_REPORT.md) explains the numerical
checks, previous grid choices and limitations.

## E387 surface example

![Surface pressure and airfoil section for the archived E387 case](e387.png)

At Re 300,289, 4° incidence and 0.08% inlet turbulence intensity, the medium
grid reached convergence at iteration 11,688. The
[surface table](e387-surface.csv) contains all 696 face centers, outward normals,
lengths, pressure coefficients, wall-traction coefficients, wall y+ values
and side labels. Columns follow the [surface conventions](../DATA_SCHEMA.md#surface).
The CSV preserves the float32 values of the original sample after round-trip
conversion. Its source is validation case `f1aae378b032317f4b1b`, with NPZ SHA-256
`aaae04744ceb64023fc99e823933bdbf157e474f11bbc31c771931050756ea4e`.

Run `python3 examples/check_e387.py` from the checkout root. The
[example](../../examples/check_e387.py) integrates pressure and shear in the
body frame, rotates the force into wind axes and computes the moment about
the quarter chord. Its absolute tolerance of 0.000001 checks this particular
CSV against the archived coefficients. The workflow has its own
[extraction checks](../../src/ao_abupt/extract.py).

To reproduce the figure in an activated preview environment, run

```bash
python -m pip install matplotlib
python examples/plot_e387.py --output work/preview/e387.png
```

## Formal pilot

[Eight accepted cases](pilot-v2.csv) cover the E387 grid, domain and
turbulence studies, a second Reynolds number and two NACA 0012 controls.
The [mesh table](meshes-v2.csv) also includes the 120 planned campaign
meshes and six independent verification meshes. Passing mesh checks alone
does not establish flow convergence.

The two E387 reference comparisons use the
[UIUC clean drag runs](../../data/reference/uiuc_e387_vol4/e387_clean.csv).
The measured specimen differs from the nominal coordinate file.
See the [experiment attribution](../../data/reference/uiuc_e387_vol4/ATTRIBUTION.txt).

| Reynolds number | Angle | CFD Cl | Measured Cl | CFD Cd | Measured Cd |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 300,289 | 4.00° | 0.82187 | 0.817 | 0.01158 | 0.0105 |
| 500,094 | 4.02° | 0.83114 | 0.833 | 0.00947 | 0.0084 |

## Timing study

All [24 separate cold starts](timing-v2.csv) reached the former one-hour
timeout. The file records complete iterations only. A residual ratio above 1
means at least one final residual exceeded its threshold. The target Cl column
records the requested lift where applicable. Achieved lift and drag remain
unknown. These runs cannot establish divergence or time to convergence.

## Local evidence

The [artifact index](artifact-digests.csv) lists relative filenames and
SHA-256 digests for the original local evidence cited in the historical
documentation. The large solver directories, logs and private machine paths
are excluded. The index supports comparison with an existing archive.
It cannot replace the original fields or the workflow's validation checks.
