"""Maximum likelihood estimation of the CIR model for the 3-month US Treasury bill rate (Table 10.3).

Data: daily 3-month Treasury bill secondary market rate DTB3 (Federal Reserve, via FRED), 2 January 1998 to
30 November 2026, divided by 100, dt = 1/252. Quotes of 0.00% (on 21 days in 2008-2015 and 2020) are set to
0.01%, the quotation step, because the CIR transition density is not defined at r = 0.
Starting values: conditional least squares of Overbeck and Ryden (1997); MLE with the noncentral chi-square
transition density (modified Bessel function, exponentially scaled), Nelder-Mead. Standard errors from the
numerical Hessian of the log-likelihood.

Author: Daniel Traian Pele
"""
import csv
from math import exp, log, sqrt
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import ive

OUTPUT = Path(__file__).resolve().parent
DT, FLOOR = 1 / 252, .0001


def load():
    with (OUTPUT / "observations.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["series"] == "DTB3"]
    return [r["date"] for r in rows], np.array([float(r["value"]) / 100 for r in rows])


def least_squares(y):
    x0, x1 = y[:-1], y[1:]
    g = np.sum((x1 - x1.mean()) * (x0 - x0.mean())) / np.sum((x0 - x0.mean()) ** 2)
    a = -log(g) / DT
    b = (x1.mean() - g * x0.mean()) / (1 - g)
    eta0, eta1 = b / (2 * a) * (g - 1) ** 2, -g * (g - 1) / a
    s2 = np.mean((x1 - b * (1 - g) - g * x0) ** 2 / (eta0 + eta1 * x0))
    return np.array([a, b, sqrt(s2)])


def loglik(p, y):
    a, b, s = p
    if a <= 0 or b <= 0 or s <= 0:
        return -1e12
    c = 2 * a / (s ** 2 * (1 - exp(-a * DT)))
    u, v = c * y[:-1] * exp(-a * DT), c * y[1:]
    q = 2 * a * b / s ** 2 - 1
    z = 2 * np.sqrt(u * v)
    return float(np.sum(log(c) - u - v + q / 2 * np.log(v / u) + np.log(ive(q, z)) + z))


def hessian(f, x, h):
    n = len(x)
    H = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            e_i, e_j = np.eye(n)[i] * h[i], np.eye(n)[j] * h[j]
            H[i, j] = (f(x + e_i + e_j) - f(x + e_i - e_j) - f(x - e_i + e_j) + f(x - e_i - e_j)) / (4 * h[i] * h[j])
    return H


def estimate(y):
    p0 = least_squares(y)
    res = minimize(lambda p: -loglik(p, y), p0, method="Nelder-Mead",
                   options={"xatol": 1e-10, "fatol": 1e-10, "maxiter": 40000, "maxfev": 80000})
    H = hessian(lambda p: loglik(p, y), res.x, res.x * 1e-3)
    se = np.sqrt(np.diag(np.linalg.inv(-H)))
    return p0, res.x, se, -res.fun


def main():
    dates, raw = load()
    y = np.maximum(raw, FLOOR)
    p0, p, se, ll = estimate(y)
    out = {"n": len(y), "start": dates[0], "end": dates[-1], "zeros": int((raw <= 0).sum()),
           "ls_a": p0[0], "ls_b": p0[1], "ls_sigma": p0[2], "a": p[0], "b": p[1], "sigma": p[2],
           "se_a": se[0], "se_b": se[1], "se_sigma": se[2], "loglik": ll, "feller": 2 * p[0] * p[1] / p[2] ** 2,
           "half_life": log(2) / p[0], "r_last": raw[-1]}
    with (OUTPUT / "SFECIRmle.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["quantity", "value"])
        w.writerows([[k, v if isinstance(v, str) else round(float(v), 8)] for k, v in out.items()])
    return out


if __name__ == "__main__":
    for k, v in main().items():
        print(f"{k:>10}: {v}")
