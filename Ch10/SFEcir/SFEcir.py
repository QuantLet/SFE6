"""Term structure of the CIR model (Figure 10.2) and a check of the closed-form bond price.

V(t,T) = exp{A(tau) - r B(tau)}, tau = T - t, psi = sqrt(a^2 + 2 sigma^2), g = 2 psi + (a + psi)(e^{psi tau} - 1),
B = 2(e^{psi tau} - 1)/g, A = (2ab/sigma^2) log{2 psi e^{(a+psi) tau/2}/g}. The script checks the formula against a
numerical solution of the Riccati equations dB/dtau = 1 - aB - sigma^2 B^2/2, dA/dtau = -abB and plots the yield
curve Y(tau) = {r B(tau) - A(tau)}/tau for a = b = sigma = 0.1 and r = 0.02, 0.05 (textbook) and 0.15.

Author: Daniel Traian Pele
"""
import csv
from math import exp, log, sqrt
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

OUTPUT = Path(__file__).resolve().parent
A_, B_, S_ = .1, .1, .1


def cir_AB(tau, a, b, sigma):
    psi = sqrt(a * a + 2 * sigma * sigma)
    g = 2 * psi + (a + psi) * (exp(psi * tau) - 1)
    return 2 * a * b / sigma ** 2 * log(2 * psi * exp((a + psi) * tau / 2) / g), 2 * (exp(psi * tau) - 1) / g


def cir_yield(r, tau, a, b, sigma):
    A, B = cir_AB(tau, a, b, sigma)
    return (r * B - A) / tau


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    sol = solve_ivp(lambda t, z: [-A_ * B_ * z[1], 1 - A_ * z[1] - S_ ** 2 * z[1] ** 2 / 2], [0, 30], [0, 0],
                    rtol=1e-12, atol=1e-13, dense_output=True)
    taus = np.linspace(.05, 30, 300)
    ode_gap = max(abs(sol.sol(t)[0] - cir_AB(t, A_, B_, S_)[0]) + abs(sol.sol(t)[1] - cir_AB(t, A_, B_, S_)[1]) for t in taus)
    fig, ax = plt.subplots(figsize=(5.5, 3.2), layout="constrained")
    ax.spines[["top", "right"]].set_visible(False)
    rows = []
    for r, color, lw in ((.02, "#6FA8FF", 1.0), (.05, "#0057D9", 1.6), (.15, "#E84A00", 1.0)):
        y = [100 * cir_yield(r, t, A_, B_, S_) for t in taus]
        ax.plot(taus, y, color=color, lw=lw, label=f"$r={r:.2f}$")
        rows.append(y)
    limit = 100 * 2 * A_ * B_ / (A_ + sqrt(A_ ** 2 + 2 * S_ ** 2))
    ax.axhline(limit, color="grey", lw=.8, ls="--", label=r"Limit $2ab/(a+\psi)$")
    ax.set_xlabel(r"Time to maturity $\tau$ (years)")
    ax.set_ylabel("Yield (%)")
    ax.set_xlim(0, 30)
    fig.legend(loc="outside lower center", ncols=4, frameon=False, fontsize=7.5)
    fig.savefig(OUTPUT / "SFEcir.pdf", transparent=True, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(OUTPUT / "SFEcir.png", dpi=180, transparent=True)
    plt.close(fig)
    with (OUTPUT / "SFEcir.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tau", "yield_r002", "yield_r005", "yield_r015"])
        for i in range(0, len(taus), 10):
            w.writerow([round(taus[i], 3)] + [round(rw[i], 6) for rw in rows])
    A10, B10 = cir_AB(10., A_, B_, S_)
    return {"ode_gap": ode_gap, "price10": exp(A10 - B10 * .05), "yield10": cir_yield(.05, 10, A_, B_, S_),
            "limit": limit / 100}


if __name__ == "__main__":
    for k, v in main().items():
        print(k, v)
