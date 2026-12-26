"""Tail parameter, Value at Risk and expected shortfall of four series with the block maxima, POT and Hill estimators and with the
normal distribution (Section 18.3.3, Table 18.2).

Author: Daniel Traian Pele
"""
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import stats

OUTPUT = Path(__file__).resolve().parent
for _n in ("SFEclose", "SFEtailGEV", "SFEtailGPareto", "SFEextremalIndex"):
    sys.path.insert(0, str(OUTPUT.parent / _n))
from SFEclose import losses  # noqa: E402
from SFEextremalIndex import blocks_index  # noqa: E402
from SFEtailGEV import block_maxima, gev_fit, gev_quantile  # noqa: E402
from SFEtailGPareto import excesses, gpd_fit, pot  # noqa: E402

Q = np.array([.99, .999])
SERIES = {"portfolio": "portfolio", "GDAXI": "DAX", "GSPC": "S\\&P 500", "BTC": "bitcoin"}
START = {"GSPC": "2000-01-01"}


def hill(x, k):
    """Hill estimator of the tail exponent alpha from the k largest observations (last axis is the sample)."""
    s = -np.sort(-np.asarray(x, float), axis=-1)[..., :k]
    return 1 / (np.log(s).mean(axis=-1) - np.log(s[..., -1]))


def hill_quantile(x, k, q):
    s = -np.sort(-np.asarray(x, float), axis=-1)
    n = s.shape[-1]
    return s[..., k - 1] * (n / k * (1 - q)) ** (-1 / hill(x, k))


def estimates(x):
    """gamma, VaR at 99% and 99.9% and expected shortfall at 99% for every method."""
    n, k = len(x), round(.05 * len(x))
    out = {}
    s = -np.sort(-x)
    v = s[(n * (1 - Q) + 1e-9).astype(int)]
    out["empirical"] = [np.nan, *v, s[:int(n * .01)].mean()]
    m, sd = x.mean(), x.std(ddof=1)
    out["normal"] = [np.nan, *(m + sd * stats.norm.ppf(Q)), m + sd * stats.norm.pdf(stats.norm.ppf(.99)) / .01]
    p = gev_fit(block_maxima(x, 20))
    es = lambda a: np.mean([gev_quantile(z ** a, *p) for z in 1 - .01 * (np.arange(400) + .5) / 400])  # noqa: E731
    out["block maxima"] = [p[0], *gev_quantile(Q ** 20, *p), es(20)]
    d = blocks_index(x, s[k], 20)
    out["block maxima, index"] = [p[0], *gev_quantile(Q ** (20 * d), *p), es(20 * d)]
    u, y = excesses(x, k)
    g, b = gpd_fit(y)
    v, e = pot(Q, u, g, b, k / n)
    out["POT"] = [g, *v, e[0]]
    a = float(hill(x, k))
    v = hill_quantile(x, k, Q)
    out["Hill"] = [1 / a, *v, v[0] * a / (a - 1) if a > 1 else np.inf]
    return {j: [float(z) for z in w] for j, w in out.items()}, float(d)


def one(name):
    x = losses(name, START.get(name, "1900-01-01"))[1]
    est, d = estimates(x)
    rng, L = np.random.default_rng(2026), 50
    boot = []
    for _ in range(300):                                    # block bootstrap, blocks of 50 days
        i = (rng.integers(0, len(x) - L, len(x) // L + 1)[:, None] + np.arange(L)).ravel()[:len(x)]
        boot.append(list(estimates(x[i])[0].values()))
    se = np.array(boot).std(axis=0, ddof=1)
    return {"n": len(x), "k": round(.05 * len(x)), "index": d, "est": est, "se": {m: [float(z) for z in s] for m, s in zip(est, se)}}


def main():
    with ProcessPoolExecutor(4) as pool:
        out = dict(zip(SERIES, pool.map(one, SERIES)))
    with (OUTPUT / "SFEhillquantile.csv").open("w", newline="") as f:
        c = csv.writer(f)
        c.writerow(["series", "method", "gamma", "VaR 99%", "VaR 99.9%", "ES 99%", "se gamma", "se VaR 99%", "se VaR 99.9%", "se ES 99%"])
        c.writerows([n, m, *(f"{z:.4f}" for z in o["est"][m] + o["se"][m])] for n, o in out.items() for m in o["est"])
    return out


if __name__ == "__main__":
    for a, o in main().items():
        print(a, o["n"], o["k"], round(o["index"], 3))
        for m in o["est"]:
            print("   ", f"{m:20s}", np.round(o["est"][m], 3), np.round(o["se"][m], 3))
