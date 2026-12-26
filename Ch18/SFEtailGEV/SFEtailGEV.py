"""Block maxima method: PP plot and QQ plot of the maxima of the portfolio losses in blocks of 20 days against the fitted GEV
distribution (Section 18.3.1, Figure 18.8).

Author: Daniel Traian Pele
"""
import csv
import sys
from pathlib import Path

import numpy as np
from scipy import optimize

OUTPUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUTPUT.parent / "SFEclose"))
from SFEclose import losses, pyplot, save  # noqa: E402


def block_maxima(x, n):
    """Maxima of consecutive blocks of n observations; the oldest observations that do not fill a block are left out."""
    return x[len(x) % n:].reshape(-1, n).max(axis=1)


def gev_cdf(x, g, m, s):
    z = (np.asarray(x, float) - m) / s
    if abs(g) < 1e-8:
        return np.exp(-np.exp(-z))
    t = np.maximum(1 + g * z, 0)
    with np.errstate(divide="ignore"):
        return np.exp(-t ** (-1 / g))


def gev_quantile(p, g, m, s):
    y = -np.log(p)
    return m - s * np.log(y) if abs(g) < 1e-8 else m + s / g * (y ** -g - 1)


def gev_loglik(theta, x):
    g, m, ls = theta
    z = (x - m) * np.exp(-ls)
    if abs(g) < 1e-8:
        return float(-len(x) * ls - (z + np.exp(-z)).sum())
    t = 1 + g * z
    if t.min() <= 0:
        return -np.inf
    lt = np.log(t)
    return float(-len(x) * ls - (1 + 1 / g) * lt.sum() - np.exp(-lt / g).sum())


def hessian(f, v, h=1e-4):
    k, e = len(v), np.eye(len(v)) * h
    return np.array([[(f(v + e[i] + e[j]) - f(v + e[i] - e[j]) - f(v - e[i] + e[j]) + f(v - e[i] - e[j])) / (4 * h * h) for j in range(k)] for i in range(k)])


def gev_fit(x, cov=False):
    """Maximum likelihood estimates (gamma, mu, sigma), optionally with the covariance matrix of (gamma, mu, log sigma)."""
    s0 = np.std(x) * np.sqrt(6) / np.pi
    best = None
    for g0 in (.1, .4):
        r = optimize.minimize(lambda v: -gev_loglik(v, x) if v[0] > -.5 else np.inf, [g0, np.mean(x) - .5772 * s0, np.log(s0)], method="Nelder-Mead",
                              options={"xatol": 1e-7, "fatol": 1e-9, "maxiter": 4000})
        if best is None or r.fun < best.fun:
            best = r
    p = (float(best.x[0]), float(best.x[1]), float(np.exp(best.x[2])))
    return (p, np.linalg.inv(-hessian(lambda v: gev_loglik(v, x), best.x))) if cov else p


def gev_var(q, p, n):
    """Quantile of a single observation from the distribution of the maximum of n observations."""
    return gev_quantile(np.asarray(q, float) ** n, *p)


def pp_qq(x, cdf, quantile, file, unit):
    """PP plot and QQ plot of a sample against a fitted distribution."""
    plt = pyplot()
    x = np.sort(x)
    p = (np.arange(1, len(x) + 1) - .5) / len(x)
    fig, ax = plt.subplots(1, 2, figsize=(5.8, 2.9), layout="constrained")
    ax[0].plot(p, cdf(x), ".", ms=3, color="#0057D9")
    ax[0].plot([0, 1], [0, 1], color="#E84A00", lw=1)
    ax[0].set(xlabel="empirical probability", ylabel="fitted probability", xlim=(0, 1), ylim=(0, 1))
    y = quantile(p)
    top = 1.03 * max(x[-1], y[-1])
    ax[1].plot(y, x, ".", ms=3, color="#0057D9")
    ax[1].plot([min(0, x[0]), top], [min(0, x[0]), top], color="#E84A00", lw=1)
    ax[1].set(xlabel=f"fitted quantile, {unit}", ylabel=f"empirical quantile, {unit}")
    save(fig, file)
    return float(np.abs(p - cdf(x)).max())


def main():
    x = losses()[1]
    out = {}
    for n in (20, 60, 120):
        m = block_maxima(x, n)
        p, V = gev_fit(m, cov=True)
        out[n] = {"blocks": len(m), "gamma": p[0], "se": float(V[0, 0] ** .5), "mu": p[1], "sigma": p[2], "var99": float(gev_var(.99, p, n)), "var95": float(gev_var(.95, p, n))}
    n = 20
    m = block_maxima(x, n)
    p = gev_fit(m)
    out["distance"] = pp_qq(m, lambda v: gev_cdf(v, *p), lambda v: gev_quantile(v, *p), OUTPUT / "SFEtailGEV", "%")
    with (OUTPUT / "SFEtailGEV.csv").open("w", newline="") as f:
        c = csv.writer(f)
        c.writerow(["block", *out[20]])
        c.writerows([k, *(f"{v:.5g}" for v in out[k].values())] for k in (20, 60, 120))
    return out


if __name__ == "__main__":
    print(main())
