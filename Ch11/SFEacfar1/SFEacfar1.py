"""Theoretical and sample autocorrelation function of AR(1) processes (Example 11.1, Figure 11.2).

X_t = alpha X_{t-1} + e_t with e_t i.i.d. N(0,1) has rho_tau = alpha^tau. The figure shows rho_tau and the
sample ACF of one simulated path of length n = 1000 (seed 2026, burn-in 500) for alpha = 0.5, 0.99 and -0.5:
fast decay, slow decay and alternating signs.

Author: Daniel Traian Pele
"""
import csv
from pathlib import Path

import numpy as np

OUTPUT = Path(__file__).resolve().parent
N, BURN, SEED, LAGS = 1000, 500, 2026, 30
ALPHAS = ((.5, "#0057D9"), (.99, "#E84A00"), (-.5, "#BA007C"))


def sample_acf(x, lags):
    z = x - x.mean()
    return np.array([np.dot(z[k:], z[:-k]) / np.dot(z, z) for k in range(1, lags + 1)])


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    rng = np.random.default_rng(SEED)
    lags = np.arange(1, LAGS + 1)
    fig, ax = plt.subplots(figsize=(5.5, 3.2), layout="constrained")
    ax.spines[["top", "right"]].set_visible(False)
    ax.axhline(0, color="black", lw=.5)
    rows, out = [], {}
    for alpha, color in ALPHAS:
        e = rng.standard_normal(N + BURN)
        x = np.zeros(N + BURN)
        for t in range(1, N + BURN):
            x[t] = alpha * x[t - 1] + e[t]
        acf = sample_acf(x[BURN:], LAGS)
        ax.plot(lags, alpha ** lags, color=color, lw=1.2, label=rf"$\alpha={alpha}$")
        ax.plot(lags, acf, "o", color=color, ms=2.5)
        rows.append((alpha, acf))
        out[alpha] = float(acf[0])
    ax.set_xlabel(r"Lag $\tau$")
    ax.set_ylabel(r"$\rho_\tau$ (line), $\hat\rho_\tau$ (dots)")
    ax.set_xlim(0, LAGS + .5)
    fig.legend(loc="outside lower center", ncols=3, frameon=False, fontsize=7.5)
    fig.savefig(OUTPUT / "SFEacfar1.pdf", transparent=True, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(OUTPUT / "SFEacfar1.png", dpi=180, transparent=True)
    plt.close(fig)
    with (OUTPUT / "SFEacfar1.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["lag"] + [f"rho_{a}" for a, _ in ALPHAS] + [f"acf_{a}" for a, _ in ALPHAS])
        for i, k in enumerate(lags):
            w.writerow([k] + [round(a ** k, 6) for a, _ in ALPHAS] + [round(acf[i], 6) for _, acf in rows])
    return {"rho1_hat": out}


if __name__ == "__main__":
    print(main())
