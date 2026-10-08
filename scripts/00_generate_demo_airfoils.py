#!/usr/bin/env python3
from pathlib import Path

from aerofoam_upt.airfoil import write_dat
from aerofoam_upt.naca import naca4_coordinates


def main() -> None:
    root = Path(__file__).resolve().parents[1] / "examples" / "raw_airfoils"
    root.mkdir(parents=True, exist_ok=True)
    for code in ("0012", "2412", "4412"):
        write_dat(root / f"naca{code}.dat", f"NACA{code}", naca4_coordinates(code))
    print(root)


if __name__ == "__main__":
    main()
