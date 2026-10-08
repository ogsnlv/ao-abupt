#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset_dir", nargs="?", default="work/dataset")
    args = parser.parse_args()
    root = Path(args.dataset_dir)
    frame = pd.read_csv(root / "index.csv")
    print(frame.groupby("split").size())
    sample_path = Path(frame.iloc[0]["result_path"])
    with np.load(sample_path) as sample:
        for key in sample.files:
            value = sample[key]
            print(f"{key:28s} shape={value.shape!s:16s} dtype={value.dtype}")
            if np.issubdtype(value.dtype, np.floating):
                assert np.all(np.isfinite(value) | np.isnan(value)), key


if __name__ == "__main__":
    main()
