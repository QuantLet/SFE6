"""Peaks-over-threshold method: PP plot and QQ plot of the excesses of the portfolio losses against the fitted generalised Pareto
distribution (Section 18.3.2, Figure 18.12).

Author: Daniel Traian Pele
"""
import csv
import sys
from pathlib import Path

import numpy as np

OUTPUT = Path(__file__).resolve().parent
for _n in ("SFEclose", "SFEtailGEV"):
    sys.path.insert(0, str(OUTPUT.parent / _n))
from SFEclose import STOCKS, losses, prices  # noqa: E402
from SFEtailGEV import pp_qq  # noqa: E402


def excesses(x, k):
    """Threshold X^(k+1) and the k excesses beyond it (last axis of x is the sample)."""
    s = -np.sort(-np.asarray(x, float), axis=-1)
    u = s[..., k]
    return u, s[..., :k] - u[..., None]


def gpd_fit(y):
    """Maximum likelihood estimates (gamma, beta) along the last axis, from the profile likelihood in tau = gamma/beta."""
    y = np.atleast_2d(np.asarray(y, float))
    scale = y.mean(axis=1, keepdims=True)
    z = y / scale
    low = -1 / z.max(axis=1)

    def profile(t):                        # t of shape (samples,), returns the profile log-likelihood per observation and gamma
        g = np.log1p(t[:, None] * z).mean(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            b = np.where(np.abs(t) < 1e-7, 1., g / np.where(np.abs(t) < 1e-7, 1., t))
            v = -np.log(b) - g - 1
        return np.where((g > -.5) & (b > 0), v, -np.inf), g, b
    grid = np.concatenate([np.linspace(-.98, 0, 40), np.geomspace(.01, 30, 80)])
    T = np.where(grid[None, :] < 0, -grid[None, :] * low[:, None], grid[None, :])
    L = np.column_stack([profile(T[:, j])[0] for j in range(T.shape[1])])
    i = np.clip(L.argmax(axis=1), 1, T.shape[1] - 2)
    r = np.arange(len(z))
    a, b = T[r, i - 1], T[r, i + 1]
    w = (np.sqrt(5) - 1) / 2
    c, d = b - w * (b - a), a + w * (b - a)
    fc, fd = profile(c)[0], profile(d)[0]
    for _ in range(45):
        left = fc > fd
        a, b = np.where(left, a, c), np.where(left, d, b)
        c, d = b - w * (b - a), a + w * (b - a)
        fc, fd = profile(c)[0], profile(d)[0]
    _, g, s = profile((a + b) / 2)
    s = s * scale[:, 0]
    return (g, s) if len(g) > 1 else (float(g[0]), float(s[0]))


def gpd_cov(g):
    """Asymptotic covariance matrix of sqrt(m) (gamma^ - gamma, beta^/beta - 1)."""
    return (1 + g) * np.array([[1 + g, -1], [-1, 2]])


def gpd_cdf(y, g, b):
    y = np.asarray(y, float)
    return 1 - np.exp(-y / b) if abs(g) < 1e-8 else 1 - np.maximum(1 + g * y / b, 0) ** (-1 / g)


def gpd_quantile(p, g, b):
    p = np.asarray(p, float)
    return -b * np.log(1 - p) if abs(g) < 1e-8 else b / g * ((1 - p) ** -g - 1)


def pot(q, u, g, b, share):
    """Value at Risk and expected shortfall at level q; share = N(u)/n."""
    h = (1 - q) / share
    with np.errstate(divide="ignore", invalid="ignore"):
        v = np.where(np.abs(g) < 1e-8, u - b * np.log(h), u + b / np.where(np.abs(g) < 1e-8, 1, g) * (h ** -np.asarray(g, float) - 1))
    return v, (v + b - g * u) / (1 - g)


def main():
    day, x = losses()
    k = round(.05 * len(x))
    u, y = excesses(x, k)
    g, b = gpd_fit(y)
    d = pp_qq(y, lambda v: gpd_cdf(v, g, b), lambda p: gpd_quantile(p, g, b), OUTPUT / "SFEtailGPareto", "%")
    v, e = pot(np.array([.95, .99, .999]), u, g, b, k / len(x))
    out = {"n": len(x), "k": k, "u": float(u), "gamma": g, "se": float((gpd_cov(g)[0, 0] / k) ** .5), "beta": b, "distance": d,
           **{f"var{a}": float(z) for a, z in zip((95, 99, 999), v)}, **{f"es{a}": float(z) for a, z in zip((95, 99, 999), e)}}
    until = np.datetime64("2012-12-31")                   # period and number of tail values of the fifth edition
    dates, p = prices(list(STOCKS))
    shares = -100 * np.diff(np.log(p[dates <= until].sum(axis=1)))       # portfolio of one share of each company
    out["old_equal"], out["old_shares"] = (gpd_fit(excesses(v, 130)[1])[0] for v in (x[day <= until], shares))
    out["old_shares_max"] = shares.max()
    with (OUTPUT / "SFEtailGPareto.csv").open("w", newline="") as f:
        csv.writer(f).writerows([k, f"{v:.5g}"] for k, v in out.items())
    return out


if __name__ == "__main__":
    print(main())
