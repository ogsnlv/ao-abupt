from __future__ import annotations

import argparse

from .case import create_cases
from .config import load_config
from .dataset import pack_dataset
from .doe import generate_manifest
from .extract import extract_cases
from .mesh import build_meshes
from .prepare import prepare_airfoils
from .runner import collect_qc, run_cases


def _common(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", default="config/workflow.example.yaml")
    return parser


def prepare() -> None:
    parser = _common("Normalize airfoils and fit CST parameters")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    print(prepare_airfoils(load_config(args.config), overwrite=args.overwrite))


def manifest() -> None:
    parser = _common("Create a Sobol Re/Ma/alpha/turbulence manifest")
    args = parser.parse_args()
    print(generate_manifest(load_config(args.config)))


def mesh() -> None:
    parser = _common("Render or execute one reusable OpenFOAM mesh per airfoil")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    meshes = build_meshes(load_config(args.config), execute=args.execute, overwrite=args.overwrite)
    print(f"Prepared {len(meshes)} mesh directories")


def cases() -> None:
    parser = _common("Create OpenFOAM cases from the manifest")
    parser.add_argument("--split", choices=["train", "validation", "test"])
    parser.add_argument("--limit", type=int)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--copy-mesh", action="store_true")
    args = parser.parse_args()
    print(
        create_cases(
            load_config(args.config),
            split=args.split,
            limit=args.limit,
            overwrite=args.overwrite,
            copy_mesh=args.copy_mesh,
        )
    )


def run() -> None:
    parser = _common("Run generated OpenFOAM cases and apply quality control")
    parser.add_argument("--split", choices=["train", "validation", "test"])
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--stream", action="store_true",
                        help="print OpenFOAM output while retaining log files")
    args = parser.parse_args()
    print(
        run_cases(
            load_config(args.config),
            split=args.split,
            jobs=args.jobs,
            limit=args.limit,
            force=args.force,
            stream=args.stream,
        )
    )



def qc() -> None:
    parser = _common("Apply quality control to CFD cases already run externally")
    parser.add_argument("--split", choices=["train", "validation", "test"])
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    print(collect_qc(load_config(args.config), split=args.split, limit=args.limit))

def extract() -> None:
    parser = _common("Extract OpenFOAM VTK fields into AB-UPT point-cloud samples")
    parser.add_argument("--split", choices=["train", "validation", "test"])
    parser.add_argument("--limit", type=int)
    parser.add_argument("--include-failed-qc", action="store_true")
    args = parser.parse_args()
    print(
        extract_cases(
            load_config(args.config),
            split=args.split,
            limit=args.limit,
            include_failed_qc=args.include_failed_qc,
        )
    )


def pack() -> None:
    parser = _common("Create the dataset index, schema, and train-only normalization stats")
    args = parser.parse_args()
    print(pack_dataset(load_config(args.config)))
