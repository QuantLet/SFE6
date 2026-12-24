"""GARCH, FIGARCH, HYGARCH, APARCH and FIAPARCH models for four return series (Section 14.7.1, Table 14.8, Figure 14.5).

Daily log returns in percent, December 2016 - November 2026, dividend-adjusted closes (EODHD); the FTSE 100 is represented by the
iShares Core FTSE 100 ETF.
Constant mean, Student-t innovations with nu degrees of freedom, maximum likelihood. All models are special cases of
  sigma_t^delta = omega/(1 - beta) + sum_(i>=1) kappa_i g(eps_(t-i)),  g(e) = (|e| - gamma e)^delta,
  kappa(L) = 1 - (1 - phi L)[1 + tau {(1 - L)^d - 1}]/(1 - beta L),
GARCH: tau = 0, delta = 2, gamma = 0; FIGARCH: tau = 1; HYGARCH: tau free; APARCH: tau = 0, delta and gamma free; FIAPARCH: tau = 1,
delta and gamma free. The sum is truncated after 1000 lags; g of the presample shocks is replaced by the sample mean. kappa_i >= 0
is imposed. Every model starts from several points, among them the estimates of the models that it contains. Standard errors: sandwich formula with numerical derivatives.

Author: Daniel Traian Pele
"""
import csv
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln

OUTPUT = Path(__file__).resolve().parent
LAGS = 1000
SERIES = ("FTSE 100", "BAYER", "SIEMENS", "VOLKSWAGEN")
MODELS = {"GARCH": (), "FIGARCH": ("d",), "HYGARCH": ("d", "tau"), "APARCH": ("gamma", "delta"), "FIAPARCH": ("d", "gamma", "delta")}
BOX = {"mu": (-1, 1), "omega": (1e-5, 5), "phi": (-.5, .9999), "beta": (-.5, .9995), "d": (.01, .99), "tau": (.01, 1.5), "gamma": (-.9999, .9999), "delta": (.3, 3.5), "nu": (2.05, 200)}


def load():
    raw = {}
    with (OUTPUT / "observations.csv").open() as f:
        for r in csv.DictReader(f):
            raw.setdefault(r["series"], []).append((r["date"], float(r["value"])))
    return {s: (np.array([d for d, _ in raw[s]][1:]), 100 * np.diff(np.log([x for _, x in raw[s]]))) for s in SERIES}


def kappa(q, model):
    k = np.arange(1., LAGS + 1)
    if model in ("GARCH", "APARCH"):
        a = np.r_[1., np.zeros(LAGS)]
    else:
        a = q.get("tau", 1.) * np.r_[1., np.cumprod((k - 1 - q["d"]) / k)]
        a[0] = 1.
    b = a - q["phi"] * np.r_[0., a[:-1]]
    c = np.empty(LAGS + 1)                               # division by (1 - beta L)
    s = 0.
    for i, v in enumerate(b.tolist()):
        s = v + q["beta"] * s
        c[i] = s
    return -c[1:]


def loglik(p, names, y, model, full=False):
    q = dict(zip(names, p))
    lam = kappa(q, model)
    if lam.min() < -1e-10 or any(not BOX[k][0] <= v <= BOX[k][1] for k, v in q.items()):
        return 1e10
    e, T, delta = y - q["mu"], len(y), q.get("delta", 2.)
    g = (np.abs(e) - q.get("gamma", 0.) * e) ** delta
    n = 1 << (T + LAGS).bit_length()
    conv = np.fft.irfft(np.fft.rfft(g, n) * np.fft.rfft(np.r_[0., lam], n), n)[:T]
    tail = np.r_[np.cumsum(lam[::-1])[::-1], np.zeros(max(T - LAGS, 0))][:T]
    s = (q["omega"] / (1 - q["beta"]) + conv + g.mean() * tail) ** (2 / delta)
    v = q["nu"]
    l = gammaln((v + 1) / 2) - gammaln(v / 2) - .5 * np.log(np.pi * (v - 2) * s) - (v + 1) / 2 * np.log1p(e * e / ((v - 2) * s))
    return (l, np.sqrt(s)) if full else -l.sum()


def optimise(names, y, model, starts):
    best = None
    first = sorted(((loglik(x, names, y, model), i) for i, x in enumerate(starts)))[:4]
    for _, i in first:
        x, last = starts[i], np.inf
        for _ in range(6):
            r = minimize(loglik, x, (names, y, model), method="Nelder-Mead", options={"maxiter": 2500, "maxfev": 2500, "xatol": 1e-6, "fatol": 1e-8, "adaptive": True})
            x = r.x
            if last - r.fun < 1e-5:
                break
            last = r.fun
        if best is None or r.fun < best.fun:
            best = r
    return best


def series(task):
    """All models of one series, from the simple to the general ones."""
    s, y = task
    found, out = {}, {}
    base = {"mu": y.mean(), "nu": 6., "tau": .97, "gamma": .3, "delta": 1.5}
    for model, extra in MODELS.items():
        names = ["mu", "omega", "phi", "beta", "nu", *extra]
        starts = []
        for d, phi, beta in ((.3, .2, .34), (.5, .2, .55), (.2, .05, .05), (.4, .3, .6), (.25, .0, .1)) if "d" in extra else ((0., .95, .85), (0., .98, .92), (0., .9, .7)):
            for dl in (1., 1.5, 2.) if "delta" in extra else (2.,):
                v = {**base, "omega": .05 * y.var() ** (dl / 2), "phi": phi, "beta": beta, "d": d, "delta": dl}
                starts.append([v[k] for k in names])
        for inner in ("GARCH", "FIGARCH", "APARCH"):
            if inner in found and set(MODELS[inner]) <= set(extra) and ("d" in MODELS[inner]) == ("d" in extra):
                v = {**base, "tau": 1., "gamma": 0., "delta": 2., **found[inner]}
                starts += [[v[k] for k in names], [{**v, "tau": .98, "gamma": .2}[k] for k in names]]
        best = optimise(names, y, model, starts)
        found[model] = dict(zip(names, best.x))
        out[model] = summary(names, y, model, best)
    return s, out


def summary(names, y, model, best):
    p, k = best.x, len(names)
    h = 1e-4 * np.maximum(np.abs(p), .05)
    f = lambda z: loglik(z, names, y, model, True)
    try:
        S = np.column_stack([(f(p + h * u)[0] - f(p - h * u)[0]) / (2 * h[i]) for i, u in enumerate(np.eye(k))])
        H = np.array([[(f(p + h * u + h * w)[0].sum() - f(p + h * u - h * w)[0].sum() - f(p - h * u + h * w)[0].sum() + f(p - h * u - h * w)[0].sum()) / (4 * h[i] * h[j])
                       for j, w in enumerate(np.eye(k))] for i, u in enumerate(np.eye(k))])
        J = np.linalg.inv(-H)
        se = np.sqrt(np.diag(J @ (S.T @ S) @ J))
    except (TypeError, IndexError, np.linalg.LinAlgError):
        se = np.full(k, np.nan)                          # estimate on the boundary of the admissible region
    l, vol = f(p)
    lam = kappa(dict(zip(names, p)), model)
    return {"par": dict(zip(names, map(float, p))), "se": dict(zip(names, map(float, se))), "loglik": float(l.sum()), "bic": float(-2 * l.sum() + k * np.log(len(y))),
                      "sum": float(lam.sum()), "vol": vol}


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    data = load()
    with ProcessPoolExecutor(4) as pool:
        out = {(s, m): v for s, d in pool.map(series, [(s, y) for s, (_, y) in data.items()]) for m, v in d.items()}
    fig, ax = plt.subplots(4, 1, figsize=(5.5, 5.4), sharex=True, layout="constrained")
    for a, (s, (d, y)) in zip(ax, data.items()):
        for m, c, ls in (("HYGARCH", "#0057D9", "-"), ("FIAPARCH", "#E84A00", "-")):
            a.plot(d.astype("datetime64[D]"), out[s, m]["vol"], color=c, ls=ls, lw=.7, label=m)
        a.set(title=s if s == "FTSE 100" else s.title(), ylabel=r"$\sigma_t$ in %", ylim=(0, None))
        a.spines[["top", "right"]].set_visible(False)
    ax[0].legend(frameon=False, fontsize=8, ncols=2)
    for e in ("pdf", "png"):
        fig.savefig(OUTPUT / f"SFECondVola.{e}", dpi=200, transparent=True, metadata={"CreationDate": None, "ModDate": None} if e == "pdf" else {"Software": None})
    plt.close(fig)
    with (OUTPUT / "SFECondVola.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["series", "model", "parameter", "estimate", "robust_se", "loglik", "bic"])
        w.writerows([[s, m, k, round(x, 8), round(v["se"][k], 8), round(v["loglik"], 4), round(v["bic"], 4)] for s in SERIES for m in MODELS for v in [out[s, m]] for k, x in v["par"].items()])
    for s in SERIES:
        out[s, "corr"] = float(np.corrcoef(out[s, "HYGARCH"]["vol"], out[s, "FIAPARCH"]["vol"])[0, 1])
    for v in out.values():
        if isinstance(v, dict):
            v["vol"] = float(np.max(v["vol"]))
    return out


if __name__ == "__main__":
    for k, v in main().items():
        print(k, v)
