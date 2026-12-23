"""Term structure shapes of the Cox-Ingersoll-Ross model (Figure 11.4).

P_T(t) = exp{A(tau) + B(tau) r}, psi = sqrt(a^2 + 2 sigma^2), g = 2 psi + (a + psi)(e^{psi tau} - 1),
A = (2ab/sigma^2) log{2 psi e^{(a+psi) tau/2}/g}, B = 2(1 - e^{psi tau})/g, yield Y = -(A + B r)/tau.
For a = b = sigma = 0.1 the long yield is Y_lim = 2ab/(psi + a) = 7.32%. The short rates r = 0.20 (above b),
r = 0.01 (below Y_lim) and r = 0.09 (between Y_lim and b) give a falling, a rising and a humped curve.

Author: Daniel Traian Pele
"""
import csv
from math import exp, log, sqrt
from pathlib import Path

import numpy as np

OUTPUT = Path(__file__).resolve().parent
A_, B_, S_ = .1, .1, .1
RATES = ((.20, "#E84A00", "falling"), (.09, "#BA007C", "humped"), (.01, "#0057D9", "rising"))


def cir_yield(r, tau, a=A_, b=B_, sigma=S_):
    psi = sqrt(a * a + 2 * sigma * sigma)
    g = 2 * psi + (a + psi) * (exp(psi * tau) - 1)
    A = 2 * a * b / sigma ** 2 * log(2 * psi * exp((a + psi) * tau / 2) / g)
    B = 2 * (1 - exp(psi * tau)) / g
    return -(A + B * r) / tau


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    taus = np.linspace(.05, 50, 500)
    limit = 2 * A_ * B_ / (A_ + sqrt(A_ ** 2 + 2 * S_ ** 2))
    fig, ax = plt.subplots(figsize=(5.5, 3.2), layout="constrained")
    ax.spines[["top", "right"]].set_visible(False)
    curves, shape = {}, {}
    for r, color, label in RATES:
        y = np.array([cir_yield(r, t) for t in taus])
        curves[r] = y
        ax.plot(taus, 100 * y, color=color, lw=1.4, label=f"$r_t={r:.2f}$ ({label})")
        shape[r] = {"max_tau": float(taus[np.argmax(y)]), "y50": float(y[-1])}
    ax.axhline(100 * limit, color="grey", lw=.8, ls="--", label=r"$Y_{lim}$")
    ax.set_xlabel(r"Time to maturity $\tau$ (years)")
    ax.set_ylabel("Yield (%)")
    ax.set_xlim(0, 50)
    fig.legend(loc="outside lower center", ncols=4, frameon=False, fontsize=7.5)
    fig.savefig(OUTPUT / "SFEcir.pdf", transparent=True, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(OUTPUT / "SFEcir.png", dpi=180, transparent=True)
    plt.close(fig)
    with (OUTPUT / "SFEcir.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tau"] + [f"yield_r{r:.2f}" for r, _, _ in RATES])
        for i in range(0, len(taus), 10):
            w.writerow([round(taus[i], 3)] + [round(curves[r][i], 6) for r, _, _ in RATES])
    return {"limit": limit, "shape": shape, "hump_peak": shape[.09]["max_tau"],
            "hump_max": float(curves[.09].max())}


if __name__ == "__main__":
    print(main())
