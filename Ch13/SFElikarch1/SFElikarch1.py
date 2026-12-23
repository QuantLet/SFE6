"""Conditional log-likelihood of simulated ARCH(1) processes with alpha = 0.5 (Section 13.1.2, Figure 13.5).

Twenty independent paths of length n = 100 and n = 1000. The unconditional variance is held at its true value 1, that is
omega = 1 - alpha, and the sum runs from t = 2 to n. Every curve is shown relative to its maximum.

Author: Daniel Traian Pele
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUTPUT = Path(__file__).resolve().parent
SIZES, PATHS, SEED, ALPHA, BURN = (100, 1000), 20, 2026, .5, 500
GRID = np.linspace(0, .99, 100)


def simulate(n):
    z = np.random.default_rng([SEED, n]).standard_normal((n + BURN, PATHS))
    e = np.empty_like(z)
    e[0] = z[0]
    for t in range(1, n + BURN):
        e[t] = z[t] * np.sqrt(1 - ALPHA + ALPHA * e[t - 1] ** 2)
    return e[BURN:]


def loglik(e, alpha):
    s2 = 1 - alpha + alpha * e[:-1] ** 2
    return -.5 * np.sum(np.log(2 * np.pi * s2) + e[1:] ** 2 / s2, axis=0)


def main():
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.5), sharey=True, layout="constrained")
    out, table = {}, [GRID]
    for ax, n in zip(axes, SIZES):
        e = simulate(n)
        ll = np.array([loglik(e, a) for a in GRID])
        best = GRID[ll.argmax(axis=0)]
        rel = ll - ll.max(axis=0)
        table.extend(rel.T)
        ax.spines[["top", "right"]].set_visible(False)
        ax.plot(GRID, rel, color="#0057D9", lw=.6, alpha=.6)
        ax.plot(best, np.zeros(PATHS), "o", color="#E84A00", ms=3.5, clip_on=False)
        ax.axvline(ALPHA, color="gray", lw=.8, ls="--")
        ax.set(xlabel=r"$\alpha$", xlim=(0, 1), ylim=(-10, .4), title=f"$n={n}$")
        out[n] = {"min": float(best.min()), "max": float(best.max()), "estimates": best}
    axes[0].set_ylabel(r"$l^b(\alpha)-\max\, l^b$")
    names = ["alpha"] + [f"n{n}_path{i + 1}" for n in SIZES for i in range(PATHS)]
    np.savetxt(OUTPUT / "SFElikarch1.csv", np.column_stack(table), delimiter=",", header=",".join(names), comments="", fmt="%.6f")
    fig.savefig(OUTPUT / "SFElikarch1.pdf", transparent=True, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(OUTPUT / "SFElikarch1.png", dpi=180, transparent=True)
    plt.close(fig)
    return out


if __name__ == "__main__":
    print(main())
