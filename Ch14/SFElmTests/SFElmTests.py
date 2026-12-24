"""Size and power of tests for long memory (Section 14.4.4, Table 14.2).

Rejection rates at the 5% level against long memory (upper tail of R/S and V/S, lower tail of the Lobato-Robinson statistic);
T = 2500, 2000 replications, seed 2026. Classical R/S (q = 0), R/S and V/S with q = 30 lags, Lobato-Robinson with m = 80.
Processes: independent noise; AR(1), alpha = 0.5; GARCH(1,1) levels, alpha = 0.1, beta = 0.85; ARFIMA(0,d,0), d = 0.2 and 0.4; and
independent noise whose mean jumps by 0.5 standard deviations in the middle of the sample (no long memory).

Author: Daniel Traian Pele
"""
import csv
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.signal import lfilter
from scipy.special import gammaln
from scipy.stats import norm

OUTPUT = Path(__file__).resolve().parent
SEED, T, R, QLAG, M = 2026, 2500, 2000, 30, 80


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


def long_run(z, q):
    """Newey-West variance of the columns of z (centred), q lags."""
    T = len(z)
    return ((z * z).sum(0) + 2 * sum((1 - j / (q + 1)) * (z[j:] * z[:-j]).sum(0) for j in range(1, q + 1))) / T


def vs(x, q):
    z = x - x.mean(0)
    S = np.cumsum(z, axis=0)
    return S.var(0) / (len(x) * long_run(z, q))


def rs(x, q):
    """R/S with the long-run standard deviation (Lo, 1991), divided by sqrt(T); q = 0 is the classical statistic."""
    z = x - x.mean(0)
    S = np.cumsum(z, axis=0)
    return (S.max(0) - S.min(0)) / np.sqrt(len(x) * long_run(z, q))


def lobrob(x, m):
    T = len(x)
    I = np.abs(np.fft.rfft(x - x.mean(0), axis=0)[1:m + 1]) ** 2 / (2 * np.pi * T)
    z = np.log(np.arange(1, m + 1))
    return np.sqrt(m) * ((z - z.mean()) @ I) / I.sum(0)


def kolmogorov(x):
    k = np.arange(1, 101)
    return 1 + 2 * np.sum((-1.) ** k * np.exp(-2 * k ** 2 * x ** 2))


def range_cdf(x):
    """Distribution function of the range of a Brownian bridge."""
    k = np.arange(1, 101)
    return 1 + 2 * np.sum((1 - 4 * k ** 2 * x ** 2) * np.exp(-2 * k ** 2 * x ** 2))


def main():
    rng = np.random.default_rng(SEED)
    cv = {"vs": brentq(lambda v: kolmogorov(np.pi * np.sqrt(v)) - .95, .05, 1), "rs": brentq(lambda v: range_cdf(v) - .95, 1, 3), "lr": norm.ppf(.05)}
    e = rng.standard_normal((T + 500, R))
    x, v = np.empty((T, R)), np.full(R, 1.)
    for t in range(T + 500):
        y = np.sqrt(v) * e[t]
        if t >= 500:
            x[t - 500] = y
        v = .05 + .1 * y ** 2 + .85 * v
    data = {"iid": e[500:], "ar": lfilter([1.], [1., -.5], e, axis=0)[500:], "garch": x,
            "fi2": gaussian(rng, fi_gamma(.2, T), T, R).T, "fi4": gaussian(rng, fi_gamma(.4, T), T, R).T,
            "shift": e[500:] + .5 * (np.arange(T) >= T // 2)[:, None]}
    out = {"cv": cv}
    with (OUTPUT / "SFElmTests.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["process", "RS_q0", f"RS_q{QLAG}", f"VS_q{QLAG}", f"LobRob_m{M}"])
        for k, z in data.items():
            out[k] = [float(np.mean(s)) for s in (rs(z, 0) > cv["rs"], rs(z, QLAG) > cv["rs"], vs(z, QLAG) > cv["vs"], lobrob(z, M) < cv["lr"])]
            w.writerow([k, *out[k]])
    return out


if __name__ == "__main__":
    for k, v in main().items():
        print(k, v)
