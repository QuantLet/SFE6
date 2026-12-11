"""The conditional probability P(a < W_t < b | W_s = x) for a standard Wiener process.

A path is simulated up to time s; given W_s = x, W_t is normal with mean x and variance t - s.
Author: Daniel Traian Pele
"""
import csv
from math import erf, sqrt
from pathlib import Path

import numpy as np

OUTPUT = Path(__file__).resolve().parent
N, SEED, S, T, HALF = 1000, 2026, .6, 1., .4          # grid, seed, s, t, half-width of (a, b) around x


def phi_cdf(z):
    return .5 * (1 + erf(z / sqrt(2)))


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    rng = np.random.default_rng(SEED)
    t = np.linspace(0, T, N + 1)
    W = np.concatenate([[0], rng.normal(0, sqrt(T / N), N).cumsum()])
    k = int(round(S / T * N))
    x = W[k]
    a, b = x - HALF, x + HALF
    sd = sqrt(T - S)
    prob = phi_cdf(HALF / sd) - phi_cdf(-HALF / sd)
    with (OUTPUT / "SFEwienerdens_summary.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["s", "t", "x", "a", "b", "probability"])
        writer.writerow([S, T, round(x, 4), round(a, 4), round(b, 4), round(prob, 4)])
    y = np.linspace(x - 4 * sd, x + 4 * sd, 400)
    dens = np.exp(-.5 * ((y - x) / sd) ** 2) / (sd * sqrt(2 * np.pi))
    scale = .25 / dens.max()                                # the density is drawn sideways at time t
    fig, ax = plt.subplots(figsize=(5.5, 2.95), layout="constrained")
    ax.spines[["top", "right"]].set_visible(False)
    ax.plot(t[:k + 1], W[:k + 1], color="#0057D9", lw=.9, label=r"Path up to $s$")
    ax.plot(t[k:], W[k:], color="#0057D9", lw=.6, alpha=.35, label=r"One possible continuation")
    ax.plot([S, T], [x, x], color="grey", ls="--", lw=.8)
    ax.scatter([S], [x], color="#BA007C", zorder=3, s=14, label=rf"$W_s = x$, $s={S}$")
    ax.axvline(T, color="black", lw=.6)
    ax.plot(T + scale * dens, y, color="#E84A00", lw=1.1, label=rf"Density of $W_t$ given $W_s=x$, $t={T:g}$")
    inside = (y >= a) & (y <= b)
    ax.fill_betweenx(y[inside], T, T + scale * dens[inside], color="#E84A00", alpha=.35,
                     label=rf"$P(a<W_t<b\mid W_s=x)={prob:.3f}$")
    ax.set(xlabel=r"Time", ylabel=r"$W_t$", xlim=(0, T + .3), xticks=[0, .2, .4, .6, .8, 1])
    fig.legend(loc="outside lower center", ncols=2, frameon=False, fontsize=8)
    fig.savefig(OUTPUT / "SFEwienerdens.pdf", transparent=True, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(OUTPUT / "SFEwienerdens.png", dpi=180, transparent=True)
    plt.close(fig)
    return {"x": x, "a": a, "b": b, "prob": prob, "s": S, "t": T}


if __name__ == "__main__":
    print(main())
