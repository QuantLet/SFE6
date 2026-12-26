"""Backtest of Value at Risk forecasts with nine models: normal distribution, empirical quantile, block maxima, POT and Hill estimator
and three models with GARCH(1,1) volatility (Section 18.4, Table 18.3, Figure 18.15).

Author: Daniel Traian Pele
"""
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import stats

OUTPUT = Path(__file__).resolve().parent
for _n in ("SFEclose", "SFEtailGEV", "SFEtailGPareto", "SFEhillquantile", "SFEextremalIndex"):
    sys.path.insert(0, str(OUTPUT.parent / _n))
from SFEclose import losses, pyplot, save  # noqa: E402
from SFEextremalIndex import blocks_index  # noqa: E402
from SFEtailGEV import block_maxima, gev_fit, gev_quantile  # noqa: E402
from SFEtailGPareto import excesses, gpd_fit, pot  # noqa: E402

W, STEP, L = 1000, 20, 20                 # window, days between two estimations of GARCH and block maxima models, block length
K, KH = 100, 50                           # number of excesses of the POT method and of observations of the Hill estimator
Q = np.array([.95, .99, .995])
MODELS = ("normal", "empirical", "block maxima", "block maxima, index", "POT", "Hill", "GARCH normal", "GARCH empirical", "GARCH POT")


def tail_models(X):
    """Forecasts of the empirical quantile, POT and Hill models from the rows of X; also the POT and Hill parameters."""
    n = X.shape[1]
    s = -np.sort(-X, axis=1)
    e = s[:, (n * (1 - Q) + 1e-9).astype(int)]
    ese = np.column_stack([s[:, :max(int(n * (1 - q) + 1e-9), 1)].mean(axis=1) for q in Q])
    u, y = excesses(X, K)
    g, b = gpd_fit(y)
    v = np.empty((len(X), 3))
    es = np.empty((len(X), 3))
    for j, q in enumerate(Q):
        v[:, j], es[:, j] = pot(q, u, g, b, K / n)
    t = s[:, :KH]
    h = np.log(t).mean(axis=1) - np.log(t[:, -1])
    hv = t[:, -1:] * (n / KH * (1 - Q)) ** (-h[:, None])
    return {"empirical": (e, ese), "POT": (v, es), "Hill": (hv, hv / (1 - h[:, None]))}, np.column_stack([g, b, h])


def garch_block(args):
    """GARCH(1,1) estimated on the last W losses; standardised residuals of the last W days and volatility forecasts for STEP days."""
    from arch import arch_model
    x, s, m = args                                          # forecasts for x[s], ..., x[s + m - 1]
    w = x[s - W:s]
    r = arch_model(w, mean="Constant", vol="GARCH", p=1, q=1, rescale=False).fit(disp="off")
    mu, om, a, b = r.params.to_numpy()
    if a + b >= .9999:
        a, b = a * .9999 / (a + b), b * .9999 / (a + b)
    y = x[s - W:s + m] - mu
    v = np.empty(len(y) + 1)
    v[0] = w.var()
    for t in range(len(y)):
        v[t + 1] = om + a * y[t] ** 2 + b * v[t]
    z = y / np.sqrt(v[:-1])
    Z = np.lib.stride_tricks.sliding_window_view(z, W)[:m]
    return mu, np.sqrt(v[W:W + m]), Z.copy()


def block_model(args):
    x, s = args
    w = x[s - W:s]
    p = gev_fit(block_maxima(w, L))
    d = blocks_index(w, np.sort(w)[-51], L)
    f = lambda c: ([gev_quantile(q ** c, *p) for q in Q], [np.mean([gev_quantile(z ** c, *p) for z in 1 - (1 - q) * (np.arange(50) + .5) / 50]) for q in Q])  # noqa: E731
    return p, d, f(L), f(L * d)


def forecasts(x, pool):
    """Value at Risk and expected shortfall forecasts for x[W], ..., x[-1] of all models: dictionary model -> two (days, levels) arrays."""
    T = len(x)
    X = np.lib.stride_tricks.sliding_window_view(x, W)[:T - W]
    parts = np.array_split(np.arange(T - W), 12)
    out, par = {}, []

    def stack(res):
        return {m: tuple(np.vstack([r[0][m][i] for r in res]) for i in (0, 1)) for m in ("empirical", "POT", "Hill")}, np.vstack([r[1] for r in res])
    a, par = stack(list(pool.map(tail_models, [X[p] for p in parts])))
    out.update(a)
    zq = stats.norm.ppf(Q)
    m, sd = X.mean(axis=1)[:, None], X.std(axis=1, ddof=1)[:, None]
    out["normal"] = (m + sd * zq, m + sd * stats.norm.pdf(zq) / (1 - Q))
    starts = np.arange(W, T, STEP)
    size = np.minimum(STEP, T - starts)
    B = list(pool.map(block_model, [(x, s) for s in starts], chunksize=8))
    for i, n in ((2, "block maxima"), (3, "block maxima, index")):
        out[n] = tuple(np.repeat(np.array([b[i][j] for b in B]), size, axis=0) for j in (0, 1))
    gev = np.repeat(np.array([[*b[0], b[1]] for b in B]), size, axis=0)
    G = list(pool.map(garch_block, [(x, s, m) for s, m in zip(starts, size)], chunksize=8))
    mu = np.repeat([g[0] for g in G], size)[:, None]
    sg = np.concatenate([g[1] for g in G])[:, None]
    Z = np.vstack([g[2] for g in G])
    a, zpar = stack(list(pool.map(tail_models, [Z[p] for p in parts])))
    for n in ("empirical", "POT"):
        out["GARCH " + n] = tuple(mu + sg * v for v in a[n])
    out["GARCH normal"] = (mu + sg * zq, mu + sg * stats.norm.pdf(zq) / (1 - Q))
    return {m: out[m] for m in MODELS}, {"pot": par, "gev": gev, "zpot": zpar}


def kupiec(n, T, a):
    f = lambda p: (T - n) * np.log(1 - p) + (n * np.log(p) if n else 0)  # noqa: E731
    return float(stats.chi2.sf(max(2 * (f(n / T) - f(a)) if n else -2 * f(a), 0), 1))


def independence(h):
    """p-value of the likelihood ratio test of independence of Christoffersen."""
    h = h.astype(int)
    n = np.zeros((2, 2))
    np.add.at(n, (h[:-1], h[1:]), 1)
    ll = lambda a, b: (a * np.log(a / (a + b)) if a else 0) + (b * np.log(b / (a + b)) if b else 0)  # noqa: E731
    return float(stats.chi2.sf(max(2 * (ll(*n[0]) + ll(*n[1]) - ll(*n.sum(axis=0))), 0), 1))


def evaluate(l, f):
    out = {}
    for m, (v, e) in f.items():
        h = l[:, None] > v
        n = h.sum(axis=0)
        out[m] = {"N": [int(i) for i in n], "p": [kupiec(int(i), len(l), 1 - q) for i, q in zip(n, Q)], "ind": independence(h[:, 1]),
                  "es": float(l[h[:, 1]].sum() / e[h[:, 1], 1].sum())}
    return out


def small_windows(x):
    """Design of the fifth edition: windows of 250 days, blocks of 40 days, 95% level, estimated every 20 days."""
    s = np.arange(250, len(x), STEP)
    g, v = [], []
    for i in s:
        p = gev_fit(block_maxima(x[i - 250:i], 40))
        g.append(p[0])
        v.append(gev_quantile(.95 ** 40, *p))
    v = np.repeat(v, np.minimum(STEP, len(x) - s))
    return {"gamma": [float(z) for z in np.quantile(g, [.05, .5, .95])], "N": int((x[250:] > v).sum()), "T": len(v), "p": kupiec(int((x[250:] > v).sum()), len(v), .05)}


def main():
    out, keep = {}, None
    with ProcessPoolExecutor(12) as pool:
        for n in ("portfolio", "GSPC", "BTC"):
            d, x = losses(n)
            f, par = forecasts(x, pool)
            l, day = x[W:], d[W:]
            out[n] = {"T": len(l), "first": str(day[0]), "models": evaluate(l, f)}
            if n == "portfolio":
                keep = (day, l, f, par)
                g = [float(f[m][0][:, 1].min()) for m in ("POT", "GARCH POT")] + [float(f[m][0][:, 1].max()) for m in ("POT", "GARCH POT")]
                out["range"] = g
                i = np.flatnonzero((day >= np.datetime64("2008-09-01")) & (day <= np.datetime64("2009-08-31")))
                out["crisis"] = {m: int((l[i] > f[m][0][i, 1]).sum()) for m in ("POT", "GARCH POT")} | {"days": len(i)}
        out["small"] = pool.submit(small_windows, losses()[1]).result()
    day, l, f, par = keep
    plt = pyplot()
    fig, ax = plt.subplots(2, 1, figsize=(5.8, 4.4), sharex=True, sharey=True, layout="constrained")
    for a, m, t in zip(ax, ("POT", "GARCH POT"), ("POT", "GARCH and POT")):
        v = f[m][0][:, 1]
        h = l > v
        a.plot(day, l, ".", ms=1, color="#9A9A9A", rasterized=True)
        a.plot(day, v, color="#0057D9", lw=.8)
        a.plot(day[h], l[h], "x", ms=3, mew=.7, color="#E84A00")
        a.set_title(t, fontsize=9)
        a.set(ylabel="loss in %", ylim=(-12, 18))
    save(fig, OUTPUT / "SFEvarEVTbacktest")
    with (OUTPUT / "SFEvarEVTbacktest.csv").open("w", newline="") as g:
        c = csv.writer(g)
        c.writerow(["series", "model", "N 95%", "N 99%", "N 99.5%", "p 95%", "p 99%", "p 99.5%", "p independence 99%", "loss/ES 99%"])
        c.writerows([n, m, *o["N"], *(f"{p:.4f}" for p in o["p"]), f"{o['ind']:.4f}", f"{o['es']:.4f}"] for n in ("portfolio", "GSPC", "BTC") for m, o in out[n]["models"].items())
    np.savez_compressed(OUTPUT / "parameters.npz", day=day.astype("datetime64[D]").astype(int), pot=par["pot"].astype("float32"), gev=par["gev"].astype("float32"), zpot=par["zpot"].astype("float32"))
    return out


if __name__ == "__main__":
    o = main()
    for n in ("portfolio", "GSPC", "BTC"):
        print(n, o[n]["T"], o[n]["first"], [round(o[n]["T"] * (1 - q), 1) for q in Q])
        for m, r in o[n]["models"].items():
            print(f"   {m:20s}", r["N"], np.round(r["p"], 3), round(r["ind"], 3), round(r["es"], 3))
    print(o["range"], o["crisis"], o["small"])
