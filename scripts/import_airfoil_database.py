#!/usr/bin/env python3
"""Import a screened, bounded subset of a pinned AeroSandbox geometry database."""
import argparse

from aerofoam_upt.config import load_config
from aerofoam_upt.geometry_catalog import import_database


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/workflow.example.yaml")
    parser.add_argument("--output-dir", required=True, help="New or empty raw-geometry directory")
    parser.add_argument("--database-dir", help="Local AeroSandbox airfoil_database directory")
    parser.add_argument("--source-version", help="Release or commit; required for --database-dir")
    parser.add_argument("--limit", type=int, default=100, help="Maximum screened unique geometries")
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    print(import_database(load_config(args.config), args.output_dir,
                          database_dir=args.database_dir, source_version=args.source_version,
                          limit=args.limit, seed=args.seed))


if __name__ == "__main__":
    main()
