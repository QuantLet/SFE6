"""Fractional Gaussian noise with H = 0.2 and H = 0.8: paths, sample and theoretical autocorrelations (Section 14.3, Figure 14.2).

Exact simulation, n = 1000, seed 2026. rho(k) = {|k+1|^(2H) - 2|k|^(2H) + |k-1|^(2H)}/2.

Author: Daniel Traian Pele
"""
import csv
from pathlib import Path

import numpy as np

OUTPUT = Path(__file__).resolve().parent
SEED, N, LAGS = 2026, 1000, 60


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


def acf(x, m):
    z = x - x.mean()
    return np.array([z[k:] @ z[:len(z) - k] for k in range(m + 1)]) / (z @ z)


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    fig, ax = plt.subplots(2, 2, figsize=(5.5, 3.8), layout="constrained", sharey="row")
    out, cols = {}, [np.arange(LAGS + 1)]
    for j, H in enumerate((.2, .8)):
        x = gaussian(np.random.default_rng(SEED), fgn_acf(H, N), N)[0]
        r, rho = acf(x, LAGS), fgn_acf(H, LAGS)
        ax[0, j].plot(x, color="#0057D9", lw=.5)
        ax[0, j].set(title=f"$H={H}$", xlabel="$t$")
        ax[1, j].bar(range(1, LAGS + 1), r[1:], color="#0057D9", width=.7, label="sample")
        ax[1, j].plot(range(1, LAGS + 1), rho[1:], color="#E84A00", lw=1.2, label="theoretical")
        ax[1, j].axhline(0, color="black", lw=.6)
        ax[1, j].set_xlabel("Lag $k$")
        cols += [r, rho]
        out[H] = {"sample1": float(r[1]), "rho1": float(rho[1]), "rho50": float(rho[50]), "sample50": float(r[50]), "sum": float(1 + 2 * fgn_acf(H, 10 ** 6)[1:].sum())}
    ax[0, 0].set_ylabel("$Y_t$")
    ax[1, 0].set_ylabel(r"$\rho_k$")
    ax[1, 1].legend(frameon=False, fontsize=8)
    for a in ax.flat:
        a.spines[["top", "right"]].set_visible(False)
    for e in ("pdf", "png"):
        fig.savefig(OUTPUT / f"SFEfgnacf.{e}", dpi=200, transparent=True, metadata={"CreationDate": None, "ModDate": None} if e == "pdf" else {"Software": None})
    plt.close(fig)
    np.savetxt(OUTPUT / "SFEfgnacf.csv", np.column_stack(cols), delimiter=",", header="lag,sample_H0.2,theory_H0.2,sample_H0.8,theory_H0.8", comments="", fmt="%.8f")
    return out


if __name__ == "__main__":
    for k, v in main().items():
        print(k, v)
