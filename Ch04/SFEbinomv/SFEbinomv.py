"""Log probabilities of a symmetric ordinary random walk after t = 100 steps and the normal log density.

Author: Daniel Traian Pele
"""
import csv
import math
from math import comb
from pathlib import Path

import numpy as np

OUTPUT = Path(__file__).resolve().parent
T = 100


def main():
    k = np.arange(T + 1)                      # number of up moves
    x = 2 * k - T                             # X_t = (u + d) B_t - t d with u = d = 1
    pmf = np.array([comb(T, int(j)) for j in k], dtype=float) / 2**T
    # The values of X_t lie two units apart, so pmf / 2 is comparable with a density.
    log_binomial = np.log(pmf / 2)
    log_normal = -x**2 / (2 * T) - .5 * math.log(2 * math.pi * T)
    assert abs(pmf.sum() - 1) < 1e-12 and abs((x**2 * pmf).sum() - T) < 1e-9
    max_gap_central = float(np.max(np.abs(log_binomial - log_normal)[np.abs(x) <= 40]))
    with (OUTPUT / "SFEbinomv.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["x", "probability", "log_probability_over_2", "log_normal_density"])
        writer.writerows(np.column_stack([x, pmf, log_binomial, log_normal]).tolist())

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(5.5, 2.95), layout="constrained")
    ax.spines[["top", "right"]].set_visible(False)
    grid = np.linspace(-T, T, 400)
    ax.plot(grid, -grid**2 / (2 * T) - .5 * math.log(2 * math.pi * T), color="#0057D9", lw=1.4,
            label=r"Normal $N(0,100)$, log density")
    ax.plot(x, log_binomial, color="#E84A00", ls="--", lw=1.2, marker=".", ms=3,
            label=r"Random walk, $\log\{P(X_{100}=x)/2\}$")
    ax.set(xlabel=r"$x$", ylabel="Logarithm")
    fig.legend(loc="outside lower center", ncols=2, frameon=False, fontsize=8)
    fig.savefig(OUTPUT / "SFEbinomv.pdf", transparent=True, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(OUTPUT / "SFEbinomv.png", dpi=180, transparent=True)
    plt.close(fig)
    return {"max_gap_central": max_gap_central, "log_binomial_100": float(log_binomial[-1]),
            "log_normal_100": float(log_normal[-1])}


if __name__ == "__main__":
    print(main())
