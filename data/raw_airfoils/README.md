# Local airfoil experiments

Place Selig or Lednicer `.dat` files here. Git ignores the contents of this
directory except this guide. The main workflow uses the separate
[pinned catalog](../README.md).

To screen your own coordinates, save the following as `config/airfoils.local.yaml`.
This example inherits the solver settings and uses a separate output directory.

```yaml
base: workflow.uav.yaml
project:
  root: work/local-airfoils
airfoils:
  input_dir: data/raw_airfoils
  import_manifest_sha256: null
  expected_pinned_sources: null
  expected_geometries: null
  augmentation:
    count_per_parent: 0
campaign:
  validation_gate: work/local-validation/validation_gate.json
```

From the repository root, after installing the Python package, run

```bash
python - <<'PY'
from ao_abupt.config import load_config
from ao_abupt.prepare import prepare_airfoils
print(prepare_airfoils(load_config("config/airfoils.local.yaml")))
PY
```

Inspect the generated airfoil index and any entries in
`work/local-airfoils/logs/preparation_rejections.json`. This checks geometry
only. A new dataset needs independent validation, adequate geometry groups
and a matching training configuration.
