"""ARFIMA(1,d,1) processes with d = 0.4 and d = -0.4, alpha = 0.5, beta = 0.3 (Section 14.6.1, Figure 14.3).

X = (1 - 0.5 L)^(-1) (1 + 0.3 L) Y with Y = ARFIMA(0,d,0), simulated exactly; n = 1000 after 1000 burn-in values, N(0,1) noise,
seed 2026. Sample autocorrelations and the theoretical ones, computed by convolving the ARMA and the fractional autocovariances.

Author: Daniel Traian Pele
"""
import csv
from pathlib import Path

import numpy as np
from scipy.signal import lfilter
from scipy.special import gammaln

OUTPUT = Path(__file__).resolve().parent
SEED, N, LAGS, ALPHA, BETA = 2026, 1000, 60, .5, .3


def fi_gamma(d, n):
    """Autocovariances of ARFIMA(0,d,0) with unit innovation variance: gamma(0) = G(1-2d)/G(1-d)^2, rho(k) = rho(k-1)(k-1+d)/(k-d)."""
    k = np.arange(1., n + 1)
    return np.exp(gammaln(1 - 2 * d) - 2 * gammaln(1 - d)) * np.cumprod(np.r_[1., (k - 1 + d) / (k - d)])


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


def theory(d, m, K=600):
    psi = lfilter([1., BETA], [1., -ALPHA], np.r_[1., np.zeros(K)])
    c = np.correlate(psi, psi, "full")                  # lags -K,...,K of the ARMA filter
    g = fi_gamma(d, m + K)
    k = np.arange(-K, K + 1)
    v = np.array([c @ g[np.abs(h - k)] for h in range(m + 1)])
    return v / v[0]


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    fig, ax = plt.subplots(2, 2, figsize=(5.5, 4), sharex="col", layout="constrained")
    out, cols = {}, [np.arange(LAGS + 1)]
    for i, d in enumerate((.4, -.4)):
        y = gaussian(np.random.default_rng(SEED), fi_gamma(d, 2 * N), 2 * N)[0]
        x = lfilter([1., BETA], [1., -ALPHA], y)[N:]
        r, rho = acf(x, LAGS), theory(d, LAGS)
        ax[i, 0].plot(x, color="#0057D9", lw=.5)
        ax[i, 0].set(title=f"$d={d}$", ylabel="$X_t$")
        ax[i, 1].bar(range(1, LAGS + 1), r[1:], color="#0057D9", width=.7, label="sample")
        ax[i, 1].plot(range(1, LAGS + 1), rho[1:], color="#E84A00", lw=1.2, label="theoretical")
        ax[i, 1].axhline(0, color="black", lw=.6)
        ax[i, 1].set(title=f"ACF, $d={d}$", ylim=(-.25, 1))
        cols += [r, rho]
        out[d] = {"sd": float(x.std()), "rho1": float(rho[1]), "rho50": float(rho[50]), "sample50": float(r[50])}
    ax[1, 0].set_xlabel("$t$")
    ax[1, 1].set_xlabel("Lag $k$")
    ax[0, 1].legend(frameon=False, fontsize=8)
    for a in ax.flat:
        a.spines[["top", "right"]].set_visible(False)
    for e in ("pdf", "png"):
        fig.savefig(OUTPUT / f"SFEarfima.{e}", dpi=200, transparent=True, metadata={"CreationDate": None, "ModDate": None} if e == "pdf" else {"Software": None})
    plt.close(fig)
    np.savetxt(OUTPUT / "SFEarfima.csv", np.column_stack(cols), delimiter=",", header="lag,sample_d0.4,theory_d0.4,sample_d-0.4,theory_d-0.4", comments="", fmt="%.8f")
    return out


if __name__ == "__main__":
    for k, v in main().items():
        print(k, v)
