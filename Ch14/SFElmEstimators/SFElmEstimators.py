"""Bias and RMSE of estimators of the memory parameter d (Section 14.5.4, Table 14.3).

T = 1000, 1000 replications, seed 2026: log-periodogram regression (GPH) and local Whittle estimator (GSP) with m = [T^0.5], [T^0.65]
and [T^0.8] frequencies, and exact Gaussian maximum likelihood (EML) for an ARFIMA(0,d,0) model with estimated mean (sample mean).
Processes: ARFIMA(0,0.4,0); ARFIMA(1,0.4,0) with alpha = 0.5, for which the EML model is misspecified; and noise with a level
shift of one standard deviation in the middle of the sample (true d = 0).

Author: Daniel Traian Pele
"""
import csv
from pathlib import Path

import numpy as np
from scipy.signal import lfilter
from scipy.special import gammaln

OUTPUT = Path(__file__).resolve().parent
SEED, T, R, BANDS = 2026, 1000, 1000, (.5, .65, .8)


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


def eml(x, grid=np.arange(-.45, .4951, .035)):
    """Durbin-Levinson recursion for each d of a grid, profile likelihood in sigma^2; parabola through the best three values."""
    x = x - x.mean(0)
    T, n = x.shape
    L = np.empty((len(grid), n))
    for i, d in enumerate(grid):
        rho = fi_gamma(d, T) / fi_gamma(d, 1)[0]
        phi, v, S, logv = np.empty(0), 1., x[0] ** 2, 0.
        for t in range(1, T):
            k = d / (t - d)                              # partial autocorrelation of fractional noise
            phi = np.r_[phi - k * phi[::-1], k]
            v *= 1 - k * k
            e = x[t] - phi @ x[t - 1::-1][:t]
            S = S + e ** 2 / v
            logv += np.log(v)
        L[i] = T * np.log(S / T) + logv
    j = np.clip(L.argmin(0), 1, len(grid) - 2)
    a, b, c = (L[j + s, np.arange(n)] for s in (-1, 0, 1))
    return np.clip(grid[j] + .5 * (grid[1] - grid[0]) * (a - c) / (a - 2 * b + c), grid[0], grid[-1])


def main():
    rng = np.random.default_rng(SEED)
    y = gaussian(rng, fi_gamma(.4, T + 500), T + 500, R).T
    data = {"fi": (.4, y[500:]), "ar": (.4, lfilter([1.], [1., -.5], y, axis=0)[500:]),
            "shift": (0., rng.standard_normal((T, R)) + (np.arange(T) >= T // 2)[:, None])}
    out = {}
    for k, (d, x) in data.items():
        lam, I = periodogram(x)
        est = {}
        for b in BANDS:
            m = int(T ** b)
            est[f"GPH_{b}"], est[f"GSP_{b}"] = gph(lam, I, m), gsp(lam, I, m)
        est["EML"] = eml(x)
        for n, e in est.items():
            out[k, n] = {"bias": float(e.mean() - d), "rmse": float(np.sqrt(np.mean((e - d) ** 2))), "sd": float(e.std())}
    out["asymptotic_sd"] = {b: (float(np.pi / np.sqrt(24 * int(T ** b))), float(.5 / np.sqrt(int(T ** b)))) for b in BANDS}
    with (OUTPUT / "SFElmEstimators.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["process", "estimator", "bias", "rmse", "sd"])
        w.writerows([[*k, *(round(z, 6) for z in v.values())] for k, v in out.items() if k != "asymptotic_sd"])
    return out


if __name__ == "__main__":
    for k, v in main().items():
        print(k, v)
