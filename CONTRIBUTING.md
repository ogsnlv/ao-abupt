# Contributing to AO-ABUPT

The [quick start](README.md#quick-start) gives you an archived CFD result and
a solver-free preview. The [run guide](docs/RUNNING.md) covers real CFD.
The model and its outputs have [separate use restrictions](ab_upt/_vendor/LICENSE).

## Run the software checks

For the complete suite use Linux x86-64, CPython 3.12 and a separate environment.
The [CPU requirements](requirements.cpu.txt) select matching PyTorch and
PyG wheels. The tests use temporary directories, small CPU training examples
and simulated solver processes. No CUDA driver or OpenFOAM installation is needed.

```bash
python3.12 -m venv .venv-cpu
source .venv-cpu/bin/activate
python -m pip install -r requirements.cpu.txt
python -m pip check
ruff check .
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -ra
```

For a smaller check, install the development dependencies in the preview
environment and run the rendering, validation and geometry tests.

```bash
python -m pip install -e '.[dev]'
python -m pytest tests/test_pipeline_render.py tests/test_validation.py tests/test_pilot_contract.py
```

Run from an editable checkout. The validation code reads reference files,
configuration and source hashes from the repository. If a previously prepared
plan rejects a change, use a fresh preview directory. Keep the old evidence
intact. Use the [independent validation process](docs/VALIDATION_PLAN.md)
before drawing conclusions from new solver settings.

## Open a pull request

1. Work on a branch and describe the behavior or research question you changed.
2. Add a regression test for a fix. For numerical changes, record the grid,
   reference conditions, acceptance criteria and observed effect. Distinguish
   software tests, synthetic data and converged CFD.
3. Run the relevant checks above. Review `git status --short`,
   `git diff --cached --stat` and `git diff --cached --check` before committing.
4. Keep local input collections, environments, credentials, case directories,
   training datasets, logs and weights out of the change. Review new data
   for redistribution rights and include its source and digest.
5. Describe what passed and what remains untested in the pull request.
   GitHub Actions checks the preview and CPU suite. It does not launch CFD.

For bug reports, give the command, platform, Python version and the shortest
relevant error excerpt. Replace private paths and identifiers before sharing.
Only load checkpoints from trusted sources.
