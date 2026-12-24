"""GARCH(1,1)-M and TGARCH(1,1)-M models for the daily returns of the DAX and of bitcoin (Section 15.6.1, Table 15.3).

Y_t = lambda sigma_t + eps_t, sigma_t^2 = omega + alpha_1 eps_{t-1}^2 1(eps_{t-1} < 0) + alpha_2 eps_{t-1}^2 1(eps_{t-1} >= 0)
+ beta sigma_{t-1}^2, simple returns, Gaussian quasi maximum likelihood with robust standard errors. DAX: December 2016 to November
2026. Bitcoin: BTC/USDT at 16:00 UTC, September 2022 to August 2026 (four years), so that the option prices of SFEbtcCalls are out of sample.

Author: Daniel Traian Pele
"""
import csv
from concurrent.futures import ProcessPoolExecutor
from math import erf, exp, log, pi, sqrt
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

OUTPUT = Path(__file__).resolve().parent
FIRST = {"DAX": "2016-12-01", "BTC": "2022-08-31"}
LAST = {"DAX": "2026-11-30", "BTC": "2026-08-31"}


def load():
    data = {k: [] for k in LAST}
    with (OUTPUT / "observations.csv").open() as f:
        for r in csv.DictReader(f):
            if FIRST[r["series"]] <= r["date"] <= LAST[r["series"]]:
                data[r["series"]].append(float(r["value"]))
    return {k: 100 * (np.array(v[1:]) / np.array(v[:-1]) - 1) for k, v in data.items()}


def terms(x, y, start):
    """Contributions to the log-likelihood; x = (omega, alpha_1, alpha_2, beta, lambda), returns in percent."""
    w, a1, a2, b, lam = x
    s2, out = start, []
    for v in y:
        s = sqrt(s2)
        e = v - lam * s
        out.append(-.5 * (log(2 * pi * s2) + e * e / s2))
        s2 = w + (a1 if e < 0 else a2) * e * e + b * s2
    return np.array(out)


def full(x, model):
    return np.array([x[0], x[1], x[1], x[2], x[3]]) if model == "GARCH" else np.asarray(x)


def fit(task):
    name, model, y = task
    ylist, start = y.tolist(), float(y.var())

    def loss(x):
        p = full(x, model)
        if p[0] <= 0 or min(p[1:4]) < 0 or (p[1] + p[2]) / 2 + p[3] >= 1:
            return 1e10
        return -terms(p, ylist, start).sum()
    best = None
    for a, b in ((.1, .8), (.05, .92)):
        first = [(1 - a - b) * start, *([a] if model == "GARCH" else [1.5 * a, .5 * a]), b, .03]
        for _ in range(3):
            r = minimize(loss, first, method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-7, "maxfev": 1500, "adaptive": True})
            first = r.x
        if best is None or r.fun < best.fun:
            best = r
    x, k = best.x, len(best.x)
    h = np.maximum(np.abs(x) * 1e-3, 1e-5)
    E = np.eye(k) * h
    f = lambda z: terms(full(z, model), ylist, start)
    G = np.array([(f(x + e) - f(x - e)) / (2 * e.sum()) for e in E]).T
    H = np.array([[(f(x + e + g).sum() - f(x + e - g).sum() - f(x - e + g).sum() + f(x - e - g).sum()) / (4 * e.sum() * g.sum()) for g in E] for e in E])
    V = np.linalg.inv(H) @ (G.T @ G) @ np.linalg.inv(H)
    return name, model, {"par": full(x, model), "se": full(np.sqrt(np.diag(V)), model), "loglik": -best.fun, "n": len(y)}


def psi(u):
    return u * exp(-u * u / 2) / sqrt(2 * pi) + (1 + u * u) * (1 + erf(u / sqrt(2))) / 2


def main():
    data = load()
    with ProcessPoolExecutor(4) as pool:
        out = {(n, m): r for n, m, r in pool.map(fit, [(n, m, y) for n, y in data.items() for m in ("GARCH", "TGARCH")])}
    for r in out.values():
        w, a1, a2, b, lam = r["par"]
        r["persistence"] = (a1 + a2) / 2 + b
        r["sd_P"] = sqrt(w / (1 - r["persistence"]))
        q = psi(lam) * (a1 - a2) + a2 * (1 + lam * lam) + b
        r["persistence_Q"], r["sd_Q"] = q, sqrt(w / (1 - q)) if q < 1 else float("nan")
    with (OUTPUT / "SFEgarchM.csv").open("w", newline="") as f:
        c = csv.writer(f)
        c.writerow(["series", "model", "parameter", "estimate", "standard_error"])
        for (n, m), r in out.items():
            for k, p, s in zip(("omega", "alpha_1", "alpha_2", "beta", "lambda"), r["par"], r["se"]):
                c.writerow([n, m, k, f"{p:.6f}", f"{s:.6f}"])
            c.writerow([n, m, "log_likelihood", f"{r['loglik']:.3f}", ""])
    return out


if __name__ == "__main__":
    for k, v in main().items():
        print(k, {a: np.round(b, 4) for a, b in v.items()})
