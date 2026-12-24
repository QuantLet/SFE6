"""Value at Risk of a portfolio of four country funds with five copulae and two types of margins (Section 17.7.1, Table 17.3).

Data: daily returns of exchange traded funds on MSCI Canada (EWC), Germany (EWG), United Kingdom (EWU) and the S&P 500 (SPY),
March 1996 to November 2026. The copulae are estimated from ranks, the VaR is the quantile of 2 million simulated returns.

Author: Daniel Traian Pele
"""
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import special, stats

OUTPUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUTPUT.parent / "SFEVaRHAC"))
from SFEVaRHAC import fit_hac, sample_hac  # noqa: E402
from SFEstaticCop import EPS, golden, log_gumbel, log_t, ranks, returns, tau_matrix  # noqa: E402

NAMES, LEVELS, N = ("EWC", "EWG", "EWU", "SPY"), (.05, .01, .001), 2_000_000
MODELS = ("Gaussian", "t", "Gumbel", "HAC binary", "HAC aggregated", "Survival HAC")


def simulate(args):
    """Portfolio returns under both types of margins; returns quantiles and batch standard errors."""
    model, p, mean, sd, tpar, seed = args
    rng, d = np.random.default_rng(seed), len(mean)
    if model in ("Gaussian", "t"):
        z = rng.standard_normal((N, d)) @ np.linalg.cholesky(p[0]).T
        u = special.ndtr(z) if model == "Gaussian" else special.stdtr(p[1], z / np.sqrt(rng.chisquare(p[1], N) / p[1])[:, None])
    else:
        u = sample_hac(p, rng, N)
        u = 1 - u if model.startswith("Survival") else u
    u = np.clip(u, EPS, 1 - EPS)
    out = {}
    for m in ("normal", "t"):
        x = mean + sd * special.ndtri(u) if m == "normal" else np.column_stack([stats.t.ppf(u[:, j], *tpar[j]) for j in range(d)])
        r = x.mean(1)
        out[m] = (np.quantile(r, LEVELS), np.quantile(r.reshape(20, -1), LEVELS, axis=1).std(1, ddof=1) / np.sqrt(20))
    return model, out


def show(tree):
    return NAMES[tree] if isinstance(tree, int) else "(" + ", ".join(show(c) for c in tree[1:]) + f"; {tree[0]:.3f})"


def nodes(tree):
    return [] if isinstance(tree, int) else [tree[0]] + [x for c in tree[1:] for x in nodes(c)]


def main():
    d, X = returns(list(NAMES))
    u = ranks(X)
    tau = tau_matrix(u)
    psi = np.sin(np.pi / 2 * tau)
    np.fill_diagonal(psi, 1)
    nu = float(np.exp(golden(lambda v: log_t(u, psi, np.exp(v)).sum(), np.log(1.5), np.log(60.), 25)))
    z = special.ndtri(u)
    P = {"Gaussian": (np.corrcoef(z.T),), "t": (psi, nu), "HAC binary": fit_hac(u), "HAC aggregated": fit_hac(u, .2), "Survival HAC": fit_hac(1 - u)}
    th = float(golden(lambda t: sum(log_gumbel(u[:, [i, j]], float(t)).sum() for i in range(4) for j in range(i)), 1.0001, 10))
    P["Gumbel"] = (th, 0, 1, 2, 3)
    tpar = [stats.t.fit(x) for x in X.T]
    with ProcessPoolExecutor(3) as pool:
        res = dict(pool.map(simulate, [(m, P[m], X.mean(0), X.std(0), tpar, 2026 + i) for i, m in enumerate(MODELS)]))
    r = X.mean(1)
    rng = np.random.default_rng(2026)
    # block bootstrap (blocks of 20 days) for the standard error of the empirical quantiles
    b = np.array([np.quantile(r[(rng.integers(0, len(r) - 20, len(r) // 20 + 1)[:, None] + np.arange(20)).ravel()[:len(r)]], LEVELS) for _ in range(500)])
    emp, se = np.quantile(r, LEVELS), b.std(0, ddof=1)
    with (OUTPUT / "SFEcopVaRindex.csv").open("w", newline="") as f:
        c = csv.writer(f)
        c.writerow(["copula", "margins", *(f"VaR_{a}" for a in LEVELS), *(f"se_{a}" for a in LEVELS)])
        c.writerows([m, k, *(f"{v:.4f}" for v in (*q[0], *q[1]))] for m, o in res.items() for k, q in o.items())
        c.writerow(["empirical", "", *(f"{v:.4f}" for v in (*emp, *se))])
    return {"n": len(d), "first": str(d[0]), "last": str(d[-1]), "res": res, "emp": emp, "se": se, "tau": tau, "psi": psi, "nu": nu, "tnu": [float(p[0]) for p in tpar], "gumbel": th,
            "trees": {m: show(P[m]) for m in ("HAC binary", "HAC aggregated", "Survival HAC")}, "nodes": {m: nodes(P[m]) for m in ("HAC binary", "HAC aggregated", "Survival HAC")}, "sd": X.std(0)}


if __name__ == "__main__":
    for k, v in main().items():
        print(k, v)
