Generate the array files after case creation:

```bash
python scripts/make_slurm_array.py \
  --config config/workflow.example.yaml \
  --openfoam-bashrc /opt/openfoam14/etc/bashrc \
  --partition compute \
  --max-concurrent 32
sbatch slurm/cfd_array.sbatch
```

Each array task runs one CFD case using the MPI rank count configured in YAML.
After the array completes, rerun the workflow quality-control/extraction stage on
the login or post-processing node.

After the array completes, collect QC without rerunning the CFD cases:

```bash
python scripts/05b_collect_qc.py --config config/workflow.example.yaml
python scripts/06_extract_cases.py --config config/workflow.example.yaml
```
