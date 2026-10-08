Place Selig-format or Lednicer-format `.dat` airfoil coordinate files here.

The public NeuralFoil repository does not currently contain its full multi-gigabyte
training dataset. This workflow therefore treats the airfoil collection as an input:
export/copy the NACA, UIUC, and generated airfoils into this directory, or provide a
CSV of CST/Kulfan parameters through `airfoils.generated_cst_csv`.
