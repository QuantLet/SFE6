"""Exact and conditional log-likelihood of an MA(1) process with beta = 0.5, n = 10 and 20 (Section 12.8, Figure 12.8).

The paths are those of SFEplotma1 (seed 2026). sigma^2 = 1 is known. Exact: N(0, Gamma) with the tridiagonal Gamma
(1 + beta^2 on the main diagonal, beta next to it). Conditional: e_t = X_t - beta e_{t-1} with e_0 = 0, which equals
the truncated AR(infinity) representation.

Author: Daniel Traian Pele
"""
import csv
from pathlib import Path

import numpy as np

OUTPUT = Path(__file__).resolve().parent
BETA, SIZES, SEED = .5, (10, 20), 2026
GRID = np.round(np.arange(-.999, 1., .001), 3)


def paths():
    rng = np.random.default_rng(SEED)
    out = {}
    for n in SIZES:
        e = rng.standard_normal(n + 1)
        out[n] = BETA * e[:-1] + e[1:]
    return out


def exact(x, b):
    n = len(x)
    gamma = (1 + b * b) * np.eye(n) + b * (np.eye(n, k=1) + np.eye(n, k=-1))
    return -.5 * (n * np.log(2 * np.pi) + np.linalg.slogdet(gamma)[1] + x @ np.linalg.solve(gamma, x))


def conditional(x, b):
    e, ss = 0., 0.
    for v in x:
        e = v - b * e
        ss += e * e
    return -.5 * (len(x) * np.log(2 * np.pi) + ss)


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    x, out, rows = paths(), {}, []
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.9), layout="constrained")
    for ax, n in zip(axes, SIZES):
        le = np.array([exact(x[n], b) for b in GRID])
        lc = np.array([conditional(x[n], b) for b in GRID])
        out[n] = {"exact": float(GRID[le.argmax()]), "conditional": float(GRID[lc.argmax()]),
                  "gap": float(abs(le.max() - lc.max())),
                  "gap_true": float(abs(exact(x[n], BETA) - conditional(x[n], BETA)))}
        ax.spines[["top", "right"]].set_visible(False)
        ax.axvline(BETA, color="gray", lw=.7, ls=":")
        ax.plot(GRID, le, color="#0057D9", lw=1.2, label="exact")
        ax.plot(GRID, lc, color="#E84A00", lw=1.2, ls="--", label="conditional")
        ax.plot(out[n]["exact"], le.max(), "o", color="#0057D9", ms=3.5)
        ax.plot(out[n]["conditional"], lc.max(), "s", color="#E84A00", ms=3.5)
        top = max(le.max(), lc.max())
        ax.set_ylim(top - 12, top + 1)
        ax.set_title(f"$n={n}$", fontsize=9)
        ax.set_xlabel(r"$\beta$")
        rows += [[n, b, round(u, 6), round(v, 6)] for b, u, v in zip(GRID[::10], le[::10], lc[::10])]
    axes[0].set_ylabel("log-likelihood")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2, frameon=False, fontsize=7.5)
    fig.savefig(OUTPUT / "SFElikma1.pdf", transparent=True, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(OUTPUT / "SFElikma1.png", dpi=180, transparent=True)
    plt.close(fig)
    with (OUTPUT / "SFElikma1.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["n", "beta", "exact_loglik", "conditional_loglik"])
        w.writerows(rows)
    return out


if __name__ == "__main__":
    print(main())
