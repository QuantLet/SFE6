"""Size and power of the ADF test under MA(1) errors (Table 11.4).

Simulates X_t = alpha X_{t-1} + beta xi_{t-1} + xi_t, xi_t i.i.d. N(0,1), n = 100 observations after a burn-in
of 100, for alpha in {1, 0.9}, beta in {-0.99, -0.9, 0, 0.9}, and runs the ADF regression with a constant and
p = 3 or p = 11 lagged differences. The table gives the share of the R = 5000 replications in which the unit
root is rejected at the nominal 5% level (MacKinnon finite-sample critical value). Seed 2026.

Author: Daniel Traian Pele
"""
import csv
from pathlib import Path

import numpy as np
from statsmodels.tsa.adfvalues import mackinnoncrit

OUTPUT = Path(__file__).resolve().parent
N, BURN, R, SEED = 100, 100, 5000, 2026
ALPHAS, BETAS, LAGS = (1., .9), (-.99, -.9, 0., .9), (3, 11)


def adf_tstats(x, p):
    """t statistics of (alpha-1) in the ADF regression with constant, one row of x per replication."""
    dx = np.diff(x, axis=1)
    y = dx[:, p:]
    cols = [np.ones_like(y), x[:, p:-1]] + [dx[:, p - i:-i] for i in range(1, p + 1)]
    X = np.stack(cols, axis=2)
    XtX = np.einsum("rti,rtj->rij", X, X)
    Xty = np.einsum("rti,rt->ri", X, y)
    b = np.linalg.solve(XtX, Xty[..., None])[..., 0]
    e = y - np.einsum("rti,ri->rt", X, b)
    s2 = (e ** 2).sum(1) / (y.shape[1] - X.shape[2])
    se = np.sqrt(s2 * np.linalg.inv(XtX)[:, 1, 1])
    return b[:, 1] / se, y.shape[1]


def main():
    rng = np.random.default_rng(SEED)
    table = {}
    for alpha in ALPHAS:
        for beta in BETAS:
            xi = rng.standard_normal((R, N + BURN + 1))
            e = xi[:, 1:] + beta * xi[:, :-1]
            x = np.zeros((R, N + BURN))
            for t in range(1, N + BURN):
                x[:, t] = alpha * x[:, t - 1] + e[:, t]
            x = x[:, BURN:]
            for p in LAGS:
                t, nobs = adf_tstats(x, p)
                crit = mackinnoncrit(N=1, regression="c", nobs=nobs)[1]
                table[(alpha, p, beta)] = float(np.mean(t < crit))
    with (OUTPUT / "SFEadfSimu.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["alpha", "p"] + [f"beta={b}" for b in BETAS])
        for alpha in ALPHAS:
            for p in LAGS:
                w.writerow([alpha, p] + [table[(alpha, p, b)] for b in BETAS])
    return {"table": table, "R": R, "n": N}


if __name__ == "__main__":
    out = main()
    for alpha in ALPHAS:
        for p in LAGS:
            print(alpha, p, [round(out["table"][(alpha, p, b)], 3) for b in BETAS])
