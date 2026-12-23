"""Kurtosis of a GARCH(1,1) process with normal innovations as a function of alpha and beta (Section 13.1.5, Figure 13.6).

Kurt = 3 + 6 alpha^2 / (1 - beta^2 - 2 alpha beta - 3 alpha^2) if 3 alpha^2 + 2 alpha beta + beta^2 < 1, otherwise infinite.

Author: Daniel Traian Pele
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUTPUT = Path(__file__).resolve().parent


def kurtosis(alpha, beta):
    d = 1 - beta ** 2 - 2 * alpha * beta - 3 * alpha ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(d > 0, 3 + 6 * alpha ** 2 / d, np.inf)


def main():
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    a, b = np.linspace(0, .6, 601), np.linspace(0, 1, 1001)
    A, B = np.meshgrid(a, b)
    k = kurtosis(A, B)
    np.savetxt(OUTPUT / "SFEkurgarch.csv", [(x, y, float(kurtosis(x, y))) for x in np.arange(0, .601, .05) for y in np.arange(0, 1, .05)],
               delimiter=",", header="alpha,beta,kurtosis", comments="", fmt="%.6f")
    fig, ax = plt.subplots(figsize=(5.5, 3.2), layout="constrained")
    ax.spines[["top", "right"]].set_visible(False)
    cs = ax.contour(A, B, np.where(np.isfinite(k), k, np.nan), levels=[3.1, 3.5, 4, 5, 6, 9], colors="#0057D9", linewidths=1)
    ax.clabel(cs, fmt=lambda v: f"{v:g}", fontsize=8)
    ax.fill_between(a, np.where(1 - 2 * a ** 2 >= 0, np.sqrt(np.maximum(1 - 2 * a ** 2, 0)) - a, 0).clip(0), 1 - a, color="#E84A00", alpha=.18, lw=0)
    ax.plot(a, 1 - a, color="#E84A00", lw=1.2)
    ax.text(.42, .62, r"$\alpha_1+\beta_1=1$", color="#E84A00")
    ax.annotate("finite variance,\ninfinite kurtosis", (.36, .56), xytext=(.44, .8), color="#E84A00", arrowprops=dict(arrowstyle="-", color="#E84A00", lw=.7))
    ax.set(xlabel=r"$\alpha_1$", ylabel=r"$\beta_1$", xlim=(0, .6), ylim=(0, 1))
    fig.savefig(OUTPUT / "SFEkurgarch.pdf", transparent=True, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(OUTPUT / "SFEkurgarch.png", dpi=180, transparent=True)
    plt.close(fig)
    return {"k": {(x, y): float(kurtosis(x, y)) for x, y in ((.1, .8), (.05, .9), (.15, .8), (.1, .85), (.1, .88), (.1, .89))}}


if __name__ == "__main__":
    print(main())
