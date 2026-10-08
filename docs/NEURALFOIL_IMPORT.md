# NeuralFoil airfoil import

NeuralFoil can evaluate DAT files, coordinate arrays, NACA/UIUC names through
AeroSandbox, and CST/Kulfan parameters. Its public repository documents an
18-parameter internal geometry representation but does not currently publish the
complete training-data archive.

Use one of these interfaces with this workflow:

1. Export every source geometry to a local `.dat` file and set
   `airfoils.input_dir`.
2. Export generated geometries to the CST CSV schema described in the README.
3. Add NACA four-digit codes directly in `airfoils.naca_codes`.

The CFD campaign must deduplicate geometries after normalization and trailing-edge
processing. Source names are not reliable unique identifiers.
