"""Black-Scholes prices of a European call as functions of the stock price for several times to maturity.

Author: Daniel Traian Pele
"""
import csv
from math import erf, exp, log, sqrt
from pathlib import Path

import numpy as np

OUTPUT = Path(__file__).resolve().parent
K, R = 100., .05
SIGMAS = (.15, .30)
TAUS = (1., .5, .25, .05)
COLORS = ("#0057D9", "#E84A00", "#1A9E5C", "#6B3FA0")


def Phi(x):
    return .5 * (1 + erf(x / sqrt(2)))


def call(S, tau, sigma, r=R, b=R, K=K):
    y = (log(S / K) + (b - sigma ** 2 / 2) * tau) / (sigma * sqrt(tau))
    return exp((b - r) * tau) * S * Phi(y + sigma * sqrt(tau)) - exp(-r * tau) * K * Phi(y)


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    S = np.linspace(60, 140, 321)
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.95), layout="constrained", sharey=True)
    for ax, sigma in zip(axes, SIGMAS):
        ax.spines[["top", "right"]].set_visible(False)
        ax.plot(S, np.maximum(S - K, 0), color="black", lw=1, label="Payoff $\\max(S-K,0)$" if sigma == SIGMAS[0] else None)
        for tau, color in zip(TAUS, COLORS):
            C = [call(s, tau, sigma) for s in S]
            rows += [[sigma, tau, s, c] for s, c in zip(S, C)]
            ax.plot(S, C, color=color, lw=1.1, label=rf"$\tau={tau:g}$" if sigma == SIGMAS[0] else None)
        ax.set(xlabel="Stock price $S$", title=rf"$\sigma={sigma:.2f}$", xlim=(60, 140), ylim=(0, 45))
    axes[0].set_ylabel(r"$C(S,\tau)$")
    fig.legend(loc="outside lower center", ncols=5, frameon=False, fontsize=8)
    fig.savefig(OUTPUT / "SFEbsprices.pdf", transparent=True, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(OUTPUT / "SFEbsprices.png", dpi=180, transparent=True)
    plt.close(fig)
    with (OUTPUT / "SFEbsprices.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["sigma", "tau", "S", "call"])
        writer.writerows([[a, b, round(c, 4), round(d, 6)] for a, b, c, d in rows])
    return {"atm_half": call(100, .5, .15), "atm_half_high": call(100, .5, .30)}


if __name__ == "__main__":
    print(main())
