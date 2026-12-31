"""Backtest of the 99% VaR and the Maximum Loss of volatility portfolios (Section 20.4, Table 20.7, Figure 20.7).

Portfolios with the given vega (profit per volatility point) on the volatility indices of the S&P 500 for 30, 93, 184 and 365 days, both signs, one day.
Risk factors: changes of the logs of the five volatility indices; estimation window of 500 days.
  VaR, 2 / VaR, 5     normal distribution, first two / all five components, equal weights
  EWMA, 5             the same with exponentially weighted covariances (0.94)
  historical          1% quantile of the profits of today's portfolio in the last 500 days
  filtered            the same with the profits divided by their EWMA volatility
  ML, 2               Maximum Loss over the ellipse of the first two components

Author: Daniel Traian Pele
"""
import sys
from pathlib import Path

import numpy as np

OUTPUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUTPUT.parent / "SFEVolaPCA"))
sys.path.insert(0, str(OUTPUT.parent / "SFEmaxLoss"))
from scipy.stats import chi2, norm  # noqa: E402

from SFEmaxLoss import PORTFOLIOS  # noqa: E402
from SFEVolaPCA import BLUE, GREY, RED, pyplot, save, vix, write  # noqa: E402

W, P, DECAY = 500, .01, .94
MODELS = ("VaR, 2", "VaR, 5", "EWMA, 5", "historical", "filtered", "ML, 2")


def coverage(k, n, p=P):
    f = k / n
    l = lambda q: k * np.log(q) + (n - k) * np.log(1 - q)
    return float(chi2.sf(2 * (l(f) - l(p)), 1)) if 0 < k < n else float(chi2.sf(-2 * n * np.log(1 - p), 1))


def main():
    plt = pyplot()
    day, x, _, _ = vix()
    d, lev, dx = np.diff(np.log(x), axis=0), x[:-1], np.diff(x, axis=0)
    n = len(d) - W
    A = np.array([s * np.array(a, float) for a in PORTFOLIOS.values() for s in (1, -1)])
    names = [f"{k}, {s}" for k in PORTFOLIOS for s in ("long", "short")]
    z, c2 = norm.ppf(1 - P), np.sqrt(chi2.ppf(1 - P, 2))
    V = np.empty((n, len(A), len(MODELS)))
    pl = dx[W:] @ A.T
    C = np.cov(d[:20], rowvar=False)
    ew = []
    for u in d:
        ew.append(C)                                                       # covariance matrix known before the day
        C = DECAY * C + (1 - DECAY) * np.outer(u, u)
    ew = np.array(ew)
    for i in range(n):
        t = i + W
        h = d[t - W:t]
        lam, g = np.linalg.eigh(np.cov(h, rowvar=False))
        lam, g = lam[::-1], g[:, ::-1]
        a = A * lev[t]                                                     # exposure to the changes of the logs
        v = (a @ g) ** 2 * lam
        s2, s5 = np.sqrt(v[:, :2].sum(axis=1)), np.sqrt(v.sum(axis=1))
        se = np.sqrt(np.einsum("ij,jk,ik->i", a, ew[t], a))
        hist = np.expm1(h) @ a.T
        past = np.sqrt(np.einsum("ij,tjk,ik->ti", a, ew[t - W + 100:t], a))
        V[i] = np.c_[z * s2, z * s5, z * se, -np.quantile(hist, P, axis=0), -np.quantile(hist[100:] / past, P, axis=0) * se, c2 * s2]
    out, rows = {"n": n, "first": str(day[W + 1]), "last": str(day[-1]), "expected": P * n}, []
    for j, name in enumerate(names):
        for k, m in enumerate(MODELS):
            hit = pl[:, j] < -V[:, j, k]
            o = {"N": int(hit.sum()), "p": coverage(int(hit.sum()), n), "excess": float((-pl[hit, j] / V[hit, j, k]).mean()) if hit.any() else np.nan, "mean": float(V[:, j, k].mean())}
            out[name, m] = o
            rows.append((name, m, *o.values()))
    write(OUTPUT / "SFEvolaBacktest.csv", ["portfolio", "model", "exceedances", "p_coverage", "mean_loss_over_var", "mean_var"], rows)
    fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.7), layout="constrained")
    for a, name in zip(ax, ("parallel, short", "butterfly, short")):
        j = names.index(name)
        for k, c, s in ((0, BLUE, "-"), (4, RED, "--")):
            a.plot(day[W + 1:], np.cumsum(pl[:, j] < -V[:, j, k]), s, color=c, lw=1.2, label={0: "two components", 4: "filtered simulation"}[k])
        a.plot(day[W + 1:], P * np.arange(1, n + 1), ":", color=GREY, lw=1, label="expected")
        a.set(title=name)
        a.xaxis.set_major_locator(plt.matplotlib.dates.YearLocator(4))
        a.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%Y"))
    ax[0].set(ylabel="exceedances")
    ax[0].legend(frameon=False, fontsize=8)
    save(fig, OUTPUT / "SFEvolaBacktest")
    return out


if __name__ == "__main__":
    for k, v in main().items():
        print(k, v)
