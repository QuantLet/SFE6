"""Monte Carlo distribution of the QML estimator of alpha in an ARCH(1) model (Section 13.1.2, Table 13.3).

True parameters omega = 0.2, alpha = 0.9 (design of Shephard, 1996), standard normal innovations, K = 5000 replications,
sample sizes n = 100, 250, 500, 1000. The conditional likelihood is maximised without the restriction alpha < 1: Fisher scoring
with step halving, all replications at once.

Author: Daniel Traian Pele
"""
import csv
from pathlib import Path

import numpy as np

OUTPUT = Path(__file__).resolve().parent
K, SEED, OMEGA, ALPHA, BURN, SIZES = 5000, 2026, .2, .9, 500, (100, 250, 500, 1000)


def simulate(rng, n):
    e = np.empty((n + BURN, K))
    z = rng.standard_normal((n + BURN, K))
    e[0] = z[0]
    for t in range(1, n + BURN):
        e[t] = z[t] * np.sqrt(OMEGA + ALPHA * e[t - 1] ** 2)
    return e[BURN:]


def loglik(y, x, w, a):
    s2 = w + a * x
    return -.5 * np.sum(np.log(s2) + y / s2, axis=0)


def fit(e):
    y, x = e[1:] ** 2, e[:-1] ** 2
    w, a = .5 * np.median(y, axis=0) + .05, np.full(K, .5)
    ll = loglik(y, x, w, a)
    for _ in range(200):
        s2 = w + a * x
        u = (y / s2 - 1) / (2 * s2)
        g = np.array([u.sum(0), (u * x).sum(0)])
        v = 1 / (2 * s2 ** 2)
        i11, i12, i22 = v.sum(0), (v * x).sum(0), (v * x * x).sum(0)
        det = i11 * i22 - i12 ** 2
        dw, da = (i22 * g[0] - i12 * g[1]) / det, (i11 * g[1] - i12 * g[0]) / det
        step = np.ones(K)
        for _ in range(30):
            wn, an = np.maximum(w + step * dw, 1e-6), np.maximum(a + step * da, 0)
            new = loglik(y, x, wn, an)
            worse = new < ll - 1e-12
            if not worse.any():
                break
            step[worse] /= 2
        ok = new >= ll - 1e-12
        change = np.max(np.abs(np.where(ok, an - a, 0)))
        w, a, ll = np.where(ok, wn, w), np.where(ok, an, a), np.where(ok, new, ll)
        if change < 1e-8:
            break
    return w, a


def main():
    out = {}
    for n in SIZES:
        w, a = fit(simulate(np.random.default_rng([SEED, n]), n))
        out[n] = {"mean": float(a.mean()), "rmse": float(np.sqrt(np.mean((a - ALPHA) ** 2))), "above": float(np.mean(a >= 1)),
                  "omega": float(w.mean())}
    with (OUTPUT / "SFEarch1qml.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["n", "mean_alpha", "rmse_alpha", "share_alpha_ge_1", "mean_omega"])
        w.writerows([n, *(round(v, 6) for v in r.values())] for n, r in out.items())
    return out


if __name__ == "__main__":
    for n, r in main().items():
        print(n, r)
