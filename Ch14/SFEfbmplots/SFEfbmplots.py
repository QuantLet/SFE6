"""Two paths of a standard fractional Brownian motion with Hurst exponents H = 0.2 and H = 0.8 (Section 14.3, Figure 14.1).

Exact simulation on 1000 grid points of [0, 1]: partial sums of fractional Gaussian noise, scaled by n^(-H). Seed 2026.

Author: Daniel Traian Pele
"""
import csv
from pathlib import Path

import numpy as np

OUTPUT = Path(__file__).resolve().parent
SEED, N = 2026, 1000


def fgn_acf(H, n):
    k = np.arange(n + 1.)
    return .5 * (np.abs(k + 1) ** (2 * H) - 2 * k ** (2 * H) + np.abs(k - 1) ** (2 * H))


def gaussian(rng, gamma, n, paths=1):
    """Exact simulation of a stationary Gaussian process with autocovariances gamma(0),...,gamma(n) (circulant embedding)."""
    c = np.r_[gamma, gamma[-2:0:-1]]
    lam = np.fft.fft(c).real
    assert lam.min() > -1e-8 * lam.max(), lam.min()
    m = len(c)
    z = rng.standard_normal((paths, m)) + 1j * rng.standard_normal((paths, m))
    return np.fft.fft(np.sqrt(np.maximum(lam, 0) / m) * z, axis=1).real[:, :n]


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    fig, ax = plt.subplots(2, 1, figsize=(5.5, 3.6), sharex=True, layout="constrained")
    t, out, cols = np.arange(N + 1) / N, {}, [np.arange(N + 1) / N]
    for a, H, c in zip(ax, (.2, .8), ("#0057D9", "#E84A00")):
        x = np.r_[0., np.cumsum(gaussian(np.random.default_rng(SEED), fgn_acf(H, N), N)[0])] * N ** -H
        a.plot(t, x, color=c, lw=.8)
        a.set(title=f"$H={H}$", ylabel="$B_t^H$", xlim=(0, 1))
        a.spines[["top", "right"]].set_visible(False)
        cols.append(x)
        dx = np.diff(x)
        out[H] = {"range": float(np.ptp(x)), "acf1": float(np.corrcoef(dx[1:], dx[:-1])[0, 1]), "acf1_theory": float(fgn_acf(H, 1)[1])}
    ax[1].set_xlabel("$t$")
    for e in ("pdf", "png"):
        fig.savefig(OUTPUT / f"SFEfbmplots.{e}", dpi=200, transparent=True, metadata={"CreationDate": None, "ModDate": None} if e == "pdf" else {"Software": None})
    plt.close(fig)
    np.savetxt(OUTPUT / "SFEfbmplots.csv", np.column_stack(cols), delimiter=",", header="t,H0.2,H0.8", comments="", fmt="%.8f")
    return out


if __name__ == "__main__":
    for k, v in main().items():
        print(k, v)
