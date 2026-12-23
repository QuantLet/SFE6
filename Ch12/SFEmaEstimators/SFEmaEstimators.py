"""Bias and RMSE of three estimators of the MA(1) parameter beta = 0.5 (Section 12.8, Table 12.2).

Yule-Walker (invertible root; the boundary sign(rho) if |rho| >= 1/2), conditional ML (= conditional least squares)
and exact ML with sigma^2 concentrated out, both maximised over a grid on [-1, 1] with step 0.005. The exact likelihood
uses the innovations algorithm. R = 5000 paths, seed 2026, e_t i.i.d. N(0,1). The asymptotic standard deviation of the
ML estimator is sqrt((1 - beta^2)/n).

Author: Daniel Traian Pele
"""
import csv
from pathlib import Path

import numpy as np

OUTPUT = Path(__file__).resolve().parent
BETA, SIZES, R, CHUNK, SEED = .5, (20, 100, 500), 5000, 500, 2026
GRID = np.round(np.linspace(-1, 1, 401), 3)


def yule_walker(x):
    z = x - 0.  # the mean is known to be zero
    r = np.sum(z[:, 1:] * z[:, :-1], axis=1) / np.sum(z * z, axis=1)
    inner = np.abs(r) < .5
    s = np.where(inner, r, .25)
    b = (1 - np.sqrt(1 - 4 * s * s)) / (2 * s)
    return np.where(inner, b, np.sign(r)), 1 - inner.mean()


def ml(x):
    n, b = x.shape[1], GRID[None, :]
    ec = np.zeros((len(x), len(GRID)))
    ee, ssc, sse = ec.copy(), ec.copy(), ec.copy()
    v = 1 + GRID ** 2
    logdet = np.zeros(len(GRID))
    for t in range(n):
        ec = x[:, t:t + 1] - b * ec
        ssc += ec * ec
        if t:
            theta = GRID / v
            v = 1 + GRID ** 2 - GRID * theta
            ee = x[:, t:t + 1] - theta * ee
        else:
            ee = np.repeat(x[:, :1], len(GRID), axis=1)
        sse += ee * ee / v
        logdet += np.log(v)
    return GRID[ssc.argmin(1)], GRID[(n * np.log(sse) + logdet).argmin(1)]


def main():
    rng = np.random.default_rng(SEED)
    out = {}
    for n in SIZES:
        est = {"yw": [], "cond": [], "exact": []}
        outside = []
        for _ in range(R // CHUNK):
            e = rng.standard_normal((CHUNK, n + 1))
            x = BETA * e[:, :-1] + e[:, 1:]
            yw, share = yule_walker(x)
            cond, exact = ml(x)
            outside.append(share)
            for key, value in zip(est, (yw, cond, exact)):
                est[key].append(value)
        out[n] = {"asy": ((1 - BETA ** 2) / n) ** .5, "outside": float(np.mean(outside))}
        for key, value in est.items():
            v = np.concatenate(value)
            out[n][key] = (float(v.mean() - BETA), float(np.sqrt(np.mean((v - BETA) ** 2))))
    with (OUTPUT / "SFEmaEstimators.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["n", "estimator", "bias", "rmse", "asymptotic_sd_ml", "share_rho_outside"])
        for n in SIZES:
            for key in ("yw", "cond", "exact"):
                w.writerow([n, key, round(out[n][key][0], 6), round(out[n][key][1], 6), round(out[n]["asy"], 6), out[n]["outside"]])
    return out


if __name__ == "__main__":
    for n, r in main().items():
        print(n, r)
