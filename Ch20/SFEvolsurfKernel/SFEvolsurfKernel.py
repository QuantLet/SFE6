"""Implied volatility surfaces of DAX and bitcoin options, local linear smoothing (Figure 20.1).

observations_dax.csv: 236 DAX options of one day, the data of the fifth edition (index 5290.36, times to maturity 0.13 to 1.96 years).
observations_btc.csv: Deribit bitcoin options on 12 December 2026, implied volatilities of out-of-the-money options from Ch06/SFEVolSurfPlot.
Regressors: moneyness S/K (F/K for bitcoin) and log time to maturity; product of two quartic kernels; bandwidths by leave-one-out cross-validation.

Author: Daniel Traian Pele
"""
import csv
import sys
from pathlib import Path

import numpy as np

OUTPUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUTPUT.parent / "SFEVolaPCA"))
from scipy.optimize import brentq  # noqa: E402
from scipy.stats import norm  # noqa: E402

from SFEVolaPCA import BLUE, pyplot, save, write  # noqa: E402


def price(S, K, r, tau, sigma, call):
    d = (np.log(S / K) + (r + sigma ** 2 / 2) * tau) / (sigma * np.sqrt(tau))
    c = S * norm.cdf(d) - K * np.exp(-r * tau) * norm.cdf(d - sigma * np.sqrt(tau))
    return c if call else c - S + K * np.exp(-r * tau)


def smooth(X, y, x0, h, leave=False):
    """Local linear estimates at the rows of x0; leave=True leaves out the observation with the same number."""
    out = np.full(len(x0), np.nan)
    for i, p in enumerate(x0):
        u = (X - p) / h
        w = np.prod(np.where(abs(u) < 1, (1 - u ** 2) ** 2, 0), axis=1)
        if leave:
            w[i] = 0
        k = w > 0
        if k.sum() < 6 or len(np.unique(X[k, 1])) < 2:
            continue
        A = np.c_[np.ones(k.sum()), X[k] - p] * np.sqrt(w[k, None])
        out[i] = np.linalg.lstsq(A, y[k] * np.sqrt(w[k]), rcond=None)[0][0]
    return out


def bandwidth(X, y):
    best = (np.inf, None)
    for a in (.03, .05, .075, .1, .15):
        for b in (.5, .75, 1, 1.5, 2):
            e = y - smooth(X, y, X, np.array([a, b]), leave=True)
            if np.isnan(e).mean() < .05 and np.nanmean(e ** 2) < best[0]:
                best = (np.nanmean(e ** 2), (a, b))
    return np.array(best[1])


def main():
    plt = pyplot()
    with (OUTPUT / "observations_dax.csv").open() as f:
        d = np.array([a for a in csv.reader(f)][1:], dtype=float)
    iv = []
    for S, K, r, tau, c, call in d:
        g = lambda s: price(S, K, r, tau, s, call) - c
        iv.append(100 * brentq(g, .02, 2) if g(.02) * g(2) < 0 else np.nan)
    iv, m = np.array(iv), d[:, 0] / d[:, 1]
    with (OUTPUT / "observations_btc.csv").open() as f:
        b = [a for a in csv.DictReader(f)]
    col = lambda k: np.array([float(a[k]) for a in b])
    sets = {"DAX": (m, d[:, 3], iv, (0.1, 2)), "bitcoin": (col("futures_USD") / col("strike_USD"), col("tau_years"), col("implied_vol_pct"), (0.04, 1))}
    fig = plt.figure(figsize=(6.6, 3.1))
    out, rows = {}, []
    for j, (name, (m, tau, v, (t0, t1))) in enumerate(sets.items()):
        k = (m > .8) & (m < 1.2) & (tau >= t0) & (tau <= t1) & ~np.isnan(v)
        X, y = np.c_[m[k], np.log(tau[k])], v[k]
        h = bandwidth(X, y)
        gm, gt = np.linspace(.8, 1.2, 25), np.linspace(np.log(tau[k].min()), np.log(tau[k].max()), 25)
        M, T = np.meshgrid(gm, gt)
        Z = smooth(X, y, np.c_[M.ravel(), T.ravel()], h).reshape(M.shape)
        ax = fig.add_subplot(1, 2, j + 1, projection="3d")
        ax.plot_surface(M, np.exp(T), Z, color=BLUE, alpha=.3, edgecolor=BLUE, linewidth=.25)
        ax.scatter(m[k], tau[k], y, s=3, color="#E84A00", depthshade=False)
        ax.view_init(22, -125)
        ax.tick_params(labelsize=7, pad=-2)
        ax.set_xticks((.8, .9, 1, 1.1, 1.2))
        ax.set_yticks((.5, 1, 1.5, 2) if name == "DAX" else (.2, .4, .6, .8))
        ax.set_xlabel("S/K" if name == "DAX" else "F/K", labelpad=-6, fontsize=8)
        ax.set_ylabel("time to maturity", labelpad=-5, fontsize=8)
        ax.set_zlabel("implied volatility in %", labelpad=-4, fontsize=8)
        ax.set_title("DAX" if name == "DAX" else "Bitcoin, 12 December 2026", fontsize=9, y=1)
        rows += [(name, float(a), float(np.exp(b)), float(c)) for a, b, c in zip(M.ravel(), T.ravel(), Z.ravel()) if c == c]
        atm = smooth(X, y, np.c_[np.ones(2), [gt[0], gt[-1]]], h)
        ends = smooth(X, y, np.array([[1.15, gt[3]], [1, gt[3]], [.87, gt[3]]]), h)
        out[name] = {"n": int(k.sum()), "h": h.tolist(), "atm_short_long": atm.tolist(), "m1.15_1_0.87": ends.tolist(), "failed": int(np.isnan(v).sum()), "tau": [float(tau[k].min()), float(tau[k].max())]}
    fig.subplots_adjust(left=.06, right=.96, bottom=.06, top=.95, wspace=.2)
    save(fig, OUTPUT / "SFEvolsurfKernel")
    write(OUTPUT / "SFEvolsurfKernel.csv", ["underlying", "moneyness", "tau_years", "implied_vol_pct"], rows)
    return out


if __name__ == "__main__":
    for k, v in main().items():
        print(k, v)
