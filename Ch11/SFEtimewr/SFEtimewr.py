"""Simulated white noise, random walk and AR(1) paths (Definitions 11.8 and 11.9, Figure 11.1).

n = 500 standard normal innovations e_t (seed 2026) give the white noise e_t, the random walk
X_t = X_{t-1} + e_t and the AR(1) process X_t = 0.9 X_{t-1} + e_t, all started at zero. The script also
returns the sample ACF of the white noise at lags 1-20 and the share inside +-1.96/sqrt(n).

Author: Daniel Traian Pele
"""
import csv
from pathlib import Path

import numpy as np

OUTPUT = Path(__file__).resolve().parent
N, SEED, ALPHA = 500, 2026, .9


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    e = np.random.default_rng(SEED).standard_normal(N)
    rw = np.cumsum(e)
    ar = np.zeros(N)
    ar[0] = e[0]
    for t in range(1, N):
        ar[t] = ALPHA * ar[t - 1] + e[t]
    z = e - e.mean()
    acf = np.array([np.dot(z[k:], z[:-k]) / np.dot(z, z) for k in range(1, 21)])
    fig, ax = plt.subplots(figsize=(5.5, 3.2), layout="constrained")
    ax.spines[["top", "right"]].set_visible(False)
    t = np.arange(1, N + 1)
    ax.plot(t, e, color="#0057D9", lw=.6, label="White noise")
    ax.plot(t, ar, color="#BA007C", lw=.9, label=rf"AR(1), $\alpha={ALPHA}$")
    ax.plot(t, rw, color="#E84A00", lw=1.1, label="Random walk")
    ax.set_xlabel("$t$")
    ax.set_ylabel("$X_t$")
    ax.set_xlim(0, N)
    fig.legend(loc="outside lower center", ncols=3, frameon=False, fontsize=7.5)
    fig.savefig(OUTPUT / "SFEtimewr.pdf", transparent=True, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(OUTPUT / "SFEtimewr.png", dpi=180, transparent=True)
    plt.close(fig)
    with (OUTPUT / "SFEtimewr.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t", "white_noise", "ar1", "random_walk"])
        w.writerows([[i + 1, round(e[i], 6), round(ar[i], 6), round(rw[i], 6)] for i in range(N)])
    return {"wn_var": float(e.var(ddof=1)), "acf_inside": float(np.mean(np.abs(acf) < 1.96 / np.sqrt(N))),
            "rw_end": float(rw[-1])}


if __name__ == "__main__":
    print(main())
