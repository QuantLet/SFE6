"""Tests of long memory against spurious long memory in the spirit of Shimotsu (2006) (Sections 14.4.3 and 14.7.1, Table 14.7).

Absolute returns of four series and the logarithm of the realised variance of bitcoin (Chapter 13), and two simulated series of the
same length: ARFIMA(0,0.4,0), and noise with three level shifts (true d = 0). Null hypothesis: the series is I(d).
  W     homogeneity of the local Whittle estimates from b = 4 subsamples, 4 (m/b) sum (d_i - mean)^2, m = [T^0.65]
  KPSS  statistic of the d-th differences, rejection for large values;   PP  Z_t of their partial sums, rejection for small values
Long-run variances with 20 lags. p-values from 1000 ARFIMA(0,d,0) series with the estimated d, to which the same steps, including
the estimation of d, are applied. Seed 2026.

Author: Daniel Traian Pele
"""
import csv
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
from scipy.signal import fftconvolve
from scipy.special import gammaln

OUTPUT = Path(__file__).resolve().parent
SEED, REP, B, Q = 2026, 1000, 4, 20
SERIES = ("FTSE 100", "BAYER", "SIEMENS", "VOLKSWAGEN")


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


def periodogram(x):
    """x: (T, series). Fourier frequencies and ordinates j = 1,...,[T/2]."""
    T = len(x)
    I = np.abs(np.fft.rfft(x - x.mean(0), axis=0)[1:T // 2 + 1]) ** 2 / (2 * np.pi * T)
    return 2 * np.pi * np.arange(1, T // 2 + 1) / T, I


def gph(lam, I, m):
    """Log-periodogram regression of Geweke and Porter-Hudak; asymptotic standard error pi/sqrt(24 m)."""
    X = np.log(4 * np.sin(lam[:m] / 2) ** 2)
    z = X - X.mean()
    return -(z @ np.log(I[:m])) / (z @ z)


def gsp(lam, I, m):
    """Local Whittle estimator of Robinson; asymptotic standard error 1/(2 sqrt(m)). Golden section on (-0.5, 1)."""
    l, I = np.log(lam[:m])[:, None], I[:m]
    R = lambda d: np.log(np.mean(I * np.exp(2 * d * l), axis=0)) - 2 * d * l.mean()
    a, b, g = np.full(I.shape[1], -.5), np.full(I.shape[1], 1.), (5 ** .5 - 1) / 2
    for _ in range(40):
        c, e = b - g * (b - a), a + g * (b - a)
        left = R(c) < R(e)
        a, b = np.where(left, a, c), np.where(left, e, b)
    return (a + b) / 2


def load():
    raw = {}
    with (OUTPUT / "observations.csv").open() as f:
        for r in csv.DictReader(f):
            raw.setdefault(r["series"], []).append(float(r["value"]))
    out = {s: 100 * np.abs(np.diff(np.log(raw[s]))) for s in SERIES}
    out["BTC log RV"] = np.log(np.array(raw["BTC RV"][1:]))
    return out


def simulate(rng, d, T, n):
    """I(d) series; for d >= 0.45 as partial sums of an I(d - 1) series."""
    if d < .45:
        return gaussian(rng, fi_gamma(d, T), T, n).T
    return np.cumsum(gaussian(rng, fi_gamma(d - 1, T), T, n).T, axis=0)


def estimate(x):
    lam, I = periodogram(x)
    return gsp(lam, I, int(len(x) ** .65))


def difference(x, d):
    """(1 - L)^d (x - mu) column by column; mu = mean for d <= 1/2, first value for d >= 3/4, weighted average between."""
    T, n = x.shape
    w = np.clip((.75 - d) / .25, 0, 1)
    z = x - (w * x.mean(0) + (1 - w) * x[0])
    j = np.arange(1., T)[:, None]
    pi = np.vstack([np.ones(n), np.cumprod((j - 1 - d) / j, axis=0)])
    return fftconvolve(z, pi, axes=0)[:T]


def long_run(z, q):
    T = len(z)
    return ((z * z).sum(0) + 2 * sum((1 - j / (q + 1)) * (z[j:] * z[:-j]).sum(0) for j in range(1, q + 1))) / T


def statistics(x):
    T = len(x)
    d = estimate(x)
    u = difference(x, d)
    e = u - u.mean(0)
    kpss = (np.cumsum(e, axis=0) ** 2).sum(0) / T ** 2 / long_run(e, Q)
    S = np.cumsum(u, axis=0)
    y, z = S[1:] - S[1:].mean(0), S[:-1] - S[:-1].mean(0)
    szz = (z * z).sum(0)
    rho = (y * z).sum(0) / szz
    r = y - rho * z
    s2, l2 = (r * r).mean(0), long_run(r, Q)
    pp = (rho - 1) * np.sqrt(szz / l2) - (l2 - s2) / 2 * T / np.sqrt(l2 * szz)
    sub = np.array([estimate(p) for p in np.array_split(x[:T // B * B], B)])
    W = 4 * int((T // B) ** .65) * ((sub - sub.mean(0)) ** 2).sum(0)
    return d, W, kpss, pp, sub


def task(a):
    k, name, x = a
    rng = np.random.default_rng([SEED, k])
    d, W, kp, pp, sub = (np.asarray(v)[..., 0] for v in statistics(x[:, None]))
    _, w0, k0, p0, _ = statistics(simulate(rng, float(d), len(x), REP))
    P = lambda c: float((1 + np.sum(c)) / (REP + 1))
    return name, {"n": len(x), "d": float(d), "sub": [float(v) for v in sub], "W": float(W), "kpss": float(kp), "pp": float(pp),
                  "pW": P(w0 >= W), "pK": P(k0 >= kp), "pP": P(p0 <= pp)}


def main():
    data, rng = load(), np.random.default_rng(SEED)
    T = 2500
    data["simulated I(0.4)"] = simulate(rng, .4, T, 1)[:, 0]
    level = np.repeat([0., 1.2, .2, 1.], T // 4)
    data["simulated level shifts"] = rng.standard_normal(T) + level
    with ProcessPoolExecutor(4) as pool:
        out = dict(pool.map(task, [(k, n, x) for k, (n, x) in enumerate(data.items())]))
    with (OUTPUT / "SFElmSpurious.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["series", "n", "d", "d_1", "d_2", "d_3", "d_4", "W", "KPSS", "PP", "p_W", "p_KPSS", "p_PP"])
        w.writerows([[s, v["n"], *(round(z, 6) for z in (v["d"], *v["sub"], v["W"], v["kpss"], v["pp"], v["pW"], v["pK"], v["pP"]))] for s, v in out.items()])
    return out


if __name__ == "__main__":
    for k, v in main().items():
        print(k, v)
