# Airfoil inputs and attribution

The default workflow reads the files in this directory directly. A preview
needs no database download or AeroSandbox installation.

## Screening catalog

The 96 coordinate files in [uav_airfoils](uav_airfoils/) are an unmodified
subset of the airfoil database shipped in
[AeroSandbox 4.2.10](https://pypi.org/project/AeroSandbox/4.2.10/).
The [package license](uav_airfoils/LICENSE-AeroSandbox.txt) accompanies them.
The original airfoil names and coordinate headers remain in each file.

The [import manifest](uav_airfoils/import_manifest.json) lists the 2,174
source files, SHA-256 digests, screening criteria and seeded selection.
Its source directory is relative to the installed package's parent directory.
The workflow verifies the manifest and all 96 selected files before fitting
CST shapes and generating 24 variants. Changes require a reviewed catalog,
an updated workflow pin and a fresh run directory.

## Experimental reference

The [UIUC E387 files](reference/uiuc_e387_vol4/) contain wind-tunnel data
by Michael S. Selig and Bryan D. McGranahan, the reference report, original
notices and a derived clean-run table. See the
[UIUC data page](https://m-selig.web.engr.illinois.edu/pd.html),
[attribution and conversion notes](reference/uiuc_e387_vol4/ATTRIBUTION.txt),
[GPL terms](reference/uiuc_e387_vol4/GPL.TXT),
[manifesto](reference/uiuc_e387_vol4/MANIFEST.html) and
[download record](reference/uiuc_e387_vol4/download_provenance.json).
The nominal [E387 coordinates](https://m-selig.web.engr.illinois.edu/ads/coord/e387.dat)
have a separate source. The performance-data terms apply to the performance
data. Keep the notices with the original files.

## Your own sections

See the [local input example](raw_airfoils/README.md). Keep private inputs
and generated CFD output outside commits. The shared repository contains
source geometry and reference measurements. Solver fields, training samples
and trained weights are generated separately.
