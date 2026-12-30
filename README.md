# AO-ABUPT · Airfoil design at prescribed lift

Which airfoil needs the least profile-drag energy while delivering the lift a mission requires?
This research project uses **OpenFOAM** to generate two-dimensional flow fields and a
conditioned **AB-UPT** model to predict them. The optimizer solves for angle of attack
at each target lift, then compares designs against a model trained on coefficients alone.

![E387 airfoil and pressure coefficient on the upper and lower surfaces at 4 degrees and Reynolds number 300,289](docs/results/e387.png)

*OpenFOAM result from the [E387 validation case](docs/results/README.md).
The pressure axis is inverted so stronger suction appears higher.*

**Research status.** The previous pilot passed eight validation cases. A separate
24-case timing study produced no accepted samples within the former one-hour
limit. The current configuration removes the individual production timeout
and requires fresh validation. Campaign-scale model accuracy and design gains
remain unverified. [See the evidence and limits](docs/TEST_REPORT.md#campaign-status).

**Usage terms.** The workflow and the model have separate licenses. The
[Emmi AI Non-Production License](ab_upt/_vendor/LICENSE) restricts use of the
AB-UPT code, derivatives and model outputs to the purposes described there.
See [licensing and data](#licensing-and-data) before reuse.

## Quick start

Clone or download this repository and run the commands from its top-level directory.

### Check a real CFD result with Python alone

```bash
python3 examples/check_e387.py
```

This example integrates pressure and shear over 696 airfoil faces using the
Python standard library. It checks the result against OpenFOAM's saved force
coefficients. You should see approximately **0.82187 lift**, **0.01158 drag**
and **−0.08377 pitching moment**. The public [surface table](docs/results/e387-surface.csv)
also lets you inspect individual faces.

### Prepare the eight validation cases

Use Python 3.12 on Linux. This preview needs neither OpenFOAM nor a GPU.

```bash
python3.12 -m venv .venv-preview
source .venv-preview/bin/activate
python -m pip install -e .
python scripts/run_validation.py --prepare-only --root work/preview
```

Expect `"status": "prepared"` and `"pilot_accepted": false`. Inspect
`work/preview/study_plan.json` and the case dictionaries inside
`work/preview/e387_medium/`. This command generates inputs only. It runs
no flow solver and starts no training.

## From geometry to a checked design

| Stage | What happens | Where to start |
| --- | --- | --- |
| Geometry | Screen 96 source airfoils, generate 24 CST variants and group related shapes into the same split. | [Inputs and provenance](data/README.md) |
| CFD | Validate E387 and NACA 0012, then schedule up to 1,920 operating points. | [Validation plan](docs/VALIDATION_PLAN.md) · [Workflow settings](config/workflow.uav.yaml) |
| Dataset | Accept converged cases, check force integration and store surface and volume point clouds. | [Data schema](docs/DATA_SCHEMA.md) |
| Training | Fit a conditioned Anchored-Branched Universal Physics Transformer and coefficient controls. | [Model changes](ab_upt/MODEL_CHANGES.md) · [Training settings](config/training.uav.yaml) |
| Design | Compare candidates at matched lift and verify selected designs with refined CFD. | [Mission](config/mission.uav.yaml) · [Experiments](docs/EXPERIMENTS.md) |

## Running the full workflow

Follow the [installation and preflight guide](docs/RUNNING.md#installation-and-preflight)
for Ubuntu 24.04 x86-64, OpenCFD OpenFOAM v2512 and the pinned CUDA environment.
The [standalone validation command](docs/RUNNING.md#run-validation-alone)
checks the pilot without launching the campaign.

The integrated pipeline can start production CFD automatically after a verified
pass. Review the [run guide](docs/RUNNING.md) and [timing study](docs/results/README.md#timing-study)
first. The default budget is 168 hours including 36 hours reserved for training.
Each production solve retains a 48,000-iteration ceiling. Raw runs, generated
training datasets and model checkpoints are excluded from the shared source.

## Development

The [contributor guide](CONTRIBUTING.md) covers CPU tests, lint and pull requests.
See the [workflow structure](docs/WORKFLOW_STRUCTURE.md) for the execution order
and the [research plan](docs/RESEARCH_PLAN.md) for hypotheses and comparison criteria.

## Licensing and data

- The workflow carries [GPL-3.0-or-later](LICENSE). [NOTICE](NOTICE) identifies
  the OpenFOAM tutorial and other upstream contributions.
- The adapted model and vendored modules come from
  [Emmi AI AB-UPT](https://github.com/Emmi-AI/anchored-branched-universal-physics-transformers/tree/2211068fd58600c52ed38de692f020e2d2b7c987).
  Keep the [ENPL](ab_upt/_vendor/LICENSE), [Notice](ab_upt/_vendor/Notice)
  and [provenance record](ab_upt/_vendor/PROVENANCE.json) with them.
- The [input guide](data/README.md) identifies the AeroSandbox coordinate
  subset and the UIUC Low-Speed Airfoil Tests data. Retain the original
  attribution and terms when sharing those files.
