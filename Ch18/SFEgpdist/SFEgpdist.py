"""Densities of the standard generalised Pareto distribution (Section 18.3.2, Figure 18.11).

Author: Daniel Traian Pele
"""
import sys
from pathlib import Path

import numpy as np

OUTPUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUTPUT.parent / "SFEclose"))
from SFEclose import pyplot, save  # noqa: E402


def gpd_pdf(x, g):
    return np.exp(-x) if g == 0 else np.maximum(1 + g * x, 0) ** (-1 / g - 1)


def main():
    plt = pyplot()
    fig, ax = plt.subplots(figsize=(5.8, 3), layout="constrained")
    x = np.linspace(0, 6, 1201)
    for g, ls, c in ((.5, "-.", "#E84A00"), (0, "-", "#0057D9"), (-.5, "--", "#BA007C")):
        ax.plot(x, gpd_pdf(x, g), ls, color=c, label=rf"$\gamma={g}$".replace("-", "-"))
    ax.set(xlabel="$x$", ylabel="density", xlim=(0, 6), ylim=(0, 1.03))
    ax.legend(frameon=False, fontsize=8)
    save(fig, OUTPUT / "SFEgpdist")
    return {"tail": [float(gpd_pdf(np.array([5.]), g)[0]) for g in (.5, 0, -.5)]}


if __name__ == "__main__":
    print(main())
