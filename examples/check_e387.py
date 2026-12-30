"""Reconstruct E387 forces from the included v2 CFD surface using only Python."""

import csv
import math
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "docs" / "results"


def read_case():
    with (RESULTS / "pilot-v2.csv").open(newline="") as stream:
        case, = (row for row in csv.DictReader(stream) if row["study"] == "e387_medium")
    with (RESULTS / "e387-surface.csv").open(newline="") as stream:
        faces = [{key: float(value) for key, value in row.items()} for row in csv.DictReader(stream)]
    return case, faces


def integrate(faces, alpha_deg):
    """Integrate pressure and friction, then rotate to the wind axes."""
    fx = fz = moment = 0.0
    for face in faces:
        dx = (-face["cp"] * face["nx"] + face["ctau_x"]) * face["ds_over_c"]
        dz = (-face["cp"] * face["nz"] + face["ctau_z"]) * face["ds_over_c"]
        fx += dx
        fz += dz
        # Pitch about the positive y axis through the quarter chord.
        moment += face["z_over_c"] * dx - (face["x_over_c"] - 0.25) * dz
    angle = math.radians(alpha_deg)
    return {
        "cl": fz * math.cos(angle) - fx * math.sin(angle),
        "cd": fx * math.cos(angle) + fz * math.sin(angle),
        "cm": moment,
    }


def main():
    case, faces = read_case()
    computed = integrate(faces, float(case["alpha_deg"]))
    print(f"E387 at {case['alpha_deg']} degrees, Re {float(case['reynolds']):,.0f}, {len(faces)} faces")
    print("       Integrated    OpenFOAM    Absolute difference")
    for key, value in computed.items():
        expected = float(case[key])
        error = abs(value - expected)
        print(f"{key.capitalize():<5} {value:11.7f} {expected:11.7f}    {error:.2e}")
        if not math.isclose(value, expected, rel_tol=0, abs_tol=1e-6):
            raise SystemExit(f"Unexpected difference in {key} for this archived example")


if __name__ == "__main__":
    main()
