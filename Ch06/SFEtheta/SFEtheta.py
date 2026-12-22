"""Theta of a European call, dC/dt, on a non-dividend-paying stock (b = r).

The surface is drawn over the stock price S and the time to maturity tau for K = 100, r = b = 0.05
and sigma = 0.25; y is defined in the Black-Scholes formula and d1 = y + sigma sqrt(tau), d2 = y.

Author: Daniel Traian Pele
"""
import csv
from math import erf
from pathlib import Path

import numpy as np

OUTPUT = Path(__file__).resolve().parent
K, R, B, SIGMA = 100., .05, .05, .25
Phi = np.vectorize(lambda x: .5 * (1 + erf(x / 2 ** .5)))


def phi(x):
    return np.exp(-x ** 2 / 2) / np.sqrt(2 * np.pi)


def greek(S, tau):
    d2 = (np.log(S / K) + (B - SIGMA ** 2 / 2) * tau) / (SIGMA * np.sqrt(tau))
    d1 = d2 + SIGMA * np.sqrt(tau)
    return -S * SIGMA * phi(d1) / (2 * np.sqrt(tau)) - R * K * np.exp(-R * tau) * Phi(d2)


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    S, tau = np.meshgrid(np.linspace(50, 150, 81), np.linspace(.05, 1, 58))
    Z = greek(S, tau)
    with (OUTPUT / "SFEtheta.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["S", "tau", "theta"])
        writer.writerows(np.column_stack([S.ravel(), tau.ravel().round(6), Z.ravel().round(6)]).tolist())
    fig = plt.figure(figsize=(4.4, 3.5))
    ax = fig.add_axes((.04, .02, .86, .96), projection="3d")
    ax.plot_surface(S, tau, Z, cmap="Blues", edgecolor="#0057D9", linewidth=.15, rstride=3, cstride=4, alpha=.95)
    ax.set(xlabel="Stock price $S$", ylabel=r"Time to maturity $\tau$", zlabel=r"$\Theta$")
    ax.view_init(elev=24, azim=-125)
    ax.set_box_aspect(None, zoom=.85)
    fig.savefig(OUTPUT / "SFEtheta.pdf", transparent=True, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(OUTPUT / "SFEtheta.png", dpi=180, transparent=True)
    plt.close(fig)
    i, j = np.unravel_index(np.argmax(Z), Z.shape)
    k, l = np.unravel_index(np.argmin(Z), Z.shape)
    return {"max": float(Z.max()), "argmax": (float(S[i, j]), float(tau[i, j])),
            "min": float(Z.min()), "argmin": (float(S[k, l]), float(tau[k, l])),
            "atm_half": float(greek(np.array(100.), np.array(.5)))}


if __name__ == "__main__":
    print(main())
