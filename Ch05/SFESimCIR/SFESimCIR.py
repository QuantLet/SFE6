"""A path of the Cox-Ingersoll-Ross process dX = alpha (mu - X) dt + sigma sqrt(X) dW (Euler scheme).

Author: Daniel Traian Pele
"""
import csv
from pathlib import Path

import numpy as np

OUTPUT = Path(__file__).resolve().parent
ALPHA, MU, SIGMA, N, SEED = 5., 1., .2, 1000, 2026


def simulate(alpha, mu, sigma, x0, n, dt, rng):
    x = np.empty(n + 1)
    x[0] = x0
    for i in range(n):
        x[i + 1] = x[i] + alpha * (mu - x[i]) * dt + sigma * np.sqrt(max(x[i], 0.0) * dt) * rng.standard_normal()
    return x


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    rng = np.random.default_rng(SEED)
    t = np.linspace(0, 1, N + 1)
    x = simulate(ALPHA, MU, SIGMA, MU, N, 1 / N, rng)
    sd = SIGMA * np.sqrt(MU / (2 * ALPHA))                  # standard deviation of the stationary Gamma law
    with (OUTPUT / "SFESimCIR.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["t", "X"])
        writer.writerows(np.column_stack([t, x]).round(6).tolist())
    with (OUTPUT / "SFESimCIR_summary.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["alpha", "mu", "sigma", "stationary_sd", "feller_2_alpha_mu", "sigma_squared", "min", "max"])
        writer.writerow([ALPHA, MU, SIGMA, round(sd, 4), 2 * ALPHA * MU, SIGMA ** 2, round(x.min(), 4), round(x.max(), 4)])
    fig, ax = plt.subplots(figsize=(5.5, 2.95), layout="constrained")
    ax.spines[["top", "right"]].set_visible(False)
    ax.plot(t, x, color="#0057D9", lw=.9, label=rf"CIR path, $\alpha={ALPHA:g}$, $\mu={MU:g}$, $\sigma={SIGMA:g}$")
    ax.axhline(MU, color="black", lw=1.2, label=r"Long-run mean $\mu$")
    ax.axhline(MU + 2 * sd, color="grey", ls="--", lw=.8, label=r"$\mu \pm 2$ stationary standard deviations")
    ax.axhline(MU - 2 * sd, color="grey", ls="--", lw=.8)
    ax.set(xlabel=r"Time $t$", ylabel=r"$X_t$", xlim=(0, 1))
    fig.legend(loc="outside lower center", ncols=2, frameon=False, fontsize=8)
    fig.savefig(OUTPUT / "SFESimCIR.pdf", transparent=True, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(OUTPUT / "SFESimCIR.png", dpi=180, transparent=True)
    plt.close(fig)
    return {"sd": sd}


if __name__ == "__main__":
    print(main())
