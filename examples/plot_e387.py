"""Plot the archived E387 case. Requires Matplotlib. Run as a script."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from check_e387 import integrate, read_case
from matplotlib.lines import Line2D

INK = "#142f44"
MUTED = "#415e71"
GRID = "#d8e4e8"
UPPER = "#007b80"
LOWER = "#c45120"


def plot(output: Path):
    case, faces = read_case()
    forces = integrate(faces, float(case["alpha_deg"]))
    fig = plt.figure(figsize=(13, 4.6), facecolor="#f7fafb")
    fig.text(.045, .823, "Eppler E387", fontsize=24, weight="bold", color=INK)
    fig.text(.045, .722, f"Re {float(case['reynolds']):,.0f}    /    "
             f"α {float(case['alpha_deg']):g}°    /    "
             f"Tu {float(case['turbulence_intensity']):.2%}", fontsize=13, color=MUTED)
    section = fig.add_axes([.045, .385, .374, .245], frameon=False)
    section.set(xlim=(-.012, 1.012), ylim=(-.08, .15), aspect="equal")
    section.set_axis_off()
    section.fill([p["x_over_c"] for p in faces], [p["z_over_c"] for p in faces], color="#d9ebed")
    section.plot([0, 1], [0, 0], lw=1, color=MUTED, ls=(0, (4, 3)))
    for x, key, label in zip([.045, .173, .303], forces, ["Lift", "Drag", "Pitch"]):
        fig.text(x, .257, label + "  $C_" + key[1] + "$", fontsize=12, color=MUTED)
        fig.text(x, .148, f"{forces[key]:.5f}", color=INK, fontsize=17, weight="bold")

    fig.add_artist(Line2D([.465, .465], [.12, .9], color=GRID, lw=1.1))
    fig.text(.525, .84, "Pressure coefficient", color=INK, fontsize=17, weight="bold")
    ax = fig.add_axes([.548, .20, .399, .56], facecolor="none")
    ax.set(xlim=(-.01, 1.01), ylim=(1.15, -1.25), yticks=[-1, -.5, 0, .5, 1])
    ax.set_xlabel("Chord position  $x/c$", color=MUTED, fontsize=12, labelpad=7)
    ax.set_ylabel("$C_p$", color=MUTED, fontsize=13, rotation=0, labelpad=13)
    ax.tick_params(colors=MUTED, length=0, pad=7, labelsize=11)
    ax.spines[:].set_visible(False)
    ax.grid(color=GRID, linewidth=.85)
    ax.axhline(0, color="#9bb1bd", linewidth=1)
    for side, label, color in [(1, "Upper", UPPER), (0, "Lower", LOWER)]:
        points = [p for p in faces if p["is_upper"] == side]
        x = [p["x_over_c"] for p in points]
        section.plot(x, [p["z_over_c"] for p in points], lw=2.5, color=color)
        ax.plot(x, [p["cp"] for p in points], color=color, lw=2.5, label=label)
    ax.legend(loc="upper right", bbox_to_anchor=(1.05, 1.225), frameon=False,
              ncol=2, columnspacing=1.0, handlelength=1.5, handletextpad=.5,
              fontsize=11, labelcolor=INK)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("work/preview/e387.png"))
    plot(parser.parse_args().output)
