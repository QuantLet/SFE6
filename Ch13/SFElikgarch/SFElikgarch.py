"""Conditional log-likelihood surface of a simulated GARCH(1,1) process, n = 500 (Section 13.1.6, Figure 13.7).

True parameters omega = 0.1, alpha = 0.1, beta = 0.8, so that the unconditional variance is 1. It is held at 1 on the whole grid,
omega = 1 - alpha - beta. The volatility recursion starts at the unconditional variance.

Author: Daniel Traian Pele
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import lfilter

OUTPUT = Path(__file__).resolve().parent
N, SEED, ALPHA, BETA, BURN = 500, 2026, .1, .8, 500


def simulate():
    z = np.random.default_rng(SEED).standard_normal(N + BURN)
    e, s2 = np.empty(N + BURN), 1.
    for t in range(N + BURN):
        e[t] = np.sqrt(s2) * z[t]
        s2 = 1 - ALPHA - BETA + ALPHA * e[t] ** 2 + BETA * s2
    return e[BURN:]


def loglik(e, a, b):
    s2 = np.r_[1., lfilter([1.], [1., -b], 1 - a - b + a * e[:-1] ** 2, zi=[b])[0]]
    return -.5 * np.sum(np.log(2 * np.pi * s2) + e ** 2 / s2)


def main():
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    e = simulate()
    a, b = np.linspace(0, .3, 121), np.linspace(.3, .99, 139)
    ll = np.array([[loglik(e, x, y) if x + y < 1 else np.nan for x in a] for y in b])
    i, j = np.unravel_index(np.nanargmax(ll), ll.shape)
    top = ll[i, j]
    ridge = np.nanmax(ll, axis=1)  # profile likelihood in beta
    inside = b[2 * (top - ridge) < 3.841]
    np.savetxt(OUTPUT / "SFElikgarch.csv", np.column_stack([b, ridge]), delimiter=",", header="beta,profile_loglik", comments="", fmt="%.6f")
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.6), layout="constrained", width_ratios=(1.25, 1))
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    drops = [-20, -10, -5, -3, -1.92, -1, -.3]
    cs = axes[0].contour(a, b, ll - top, levels=drops, colors="#0057D9", linestyles="solid", linewidths=[.7, .7, .7, .7, 1.4, .7, .7])
    axes[0].clabel(cs, fmt=lambda v: f"{v:g}", fontsize=7)
    axes[0].plot(ALPHA, BETA, "x", color="black", ms=6)
    axes[0].plot(a[j], b[i], "o", color="#E84A00", ms=4)
    axes[0].plot(a, 1 - a, color="gray", lw=.8, ls="--")
    axes[0].set(xlabel=r"$\alpha$", ylabel=r"$\beta$", ylim=(b[0], 1))
    axes[1].plot(b, ridge - top, color="#0057D9", lw=1.3)
    axes[1].axhline(-1.92, color="gray", lw=.8, ls="--")
    axes[1].axvline(BETA, color="gray", lw=.8, ls=":")
    axes[1].plot(b[i], 0, "o", color="#E84A00", ms=4)
    axes[1].set(xlabel=r"$\beta$", ylabel="profile log-likelihood", ylim=(-10, .8), xlim=(b[0], 1))
    fig.savefig(OUTPUT / "SFElikgarch.pdf", transparent=True, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(OUTPUT / "SFElikgarch.png", dpi=180, transparent=True)
    plt.close(fig)
    return {"alpha": float(a[j]), "beta": float(b[i]), "low": float(inside.min()), "high": float(inside.max()), "true_drop": float(2 * (top - loglik(e, ALPHA, BETA)))}


if __name__ == "__main__":
    print(main())
