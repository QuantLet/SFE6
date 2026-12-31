"""Conditional volatility of BMW with neural networks (Section 19.6, Table 19.4, Figure 19.21).

Daily log returns of BMW, Mercedes-Benz and Volkswagen, January 2000 - November 2026. The networks have the last three returns of the three
companies as input, as in the fifth edition, and are re-estimated every year from 2008 with all past data. Estimators of the variance:
  difference   network for Z^2 minus square of the network for Z (least squares)
  residuals    network for the squared residuals (least squares)
  likelihood   variance = exp(output), Gaussian likelihood
  memory       the same with four further inputs: exponentially weighted variances of BMW (weights 0.8, 0.94, 0.985) and of the sector
  GARCH        GARCH(1,1), Gaussian quasi maximum likelihood

Author: Daniel Traian Pele
"""
import os
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

OUTPUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUTPUT.parent / "SFEnnfit"))
from arch import arch_model  # noqa: E402

from SFEnnfit import BLUE, GREY, RED, diebold_mariano, pyplot, save, series, train, write  # noqa: E402

FIRST, MODELS = 2008, ("difference", "residuals", "likelihood", "memory", "GARCH")


def square(y, z):
    return ((y - z) ** 2)[..., 0]


def gauss(y, z):
    return (y + z * (-y).exp())[..., 0]


def ewma(v, lam):
    out, a = np.empty(len(v)), v[:50].mean()
    for t, x in enumerate(v):
        a = out[t] = lam * a + (1 - lam) * x
    return out


def data(names=("BMW", "MBG", "VOW"), extra=()):
    """Days, returns Z[t] and inputs known on day t - 1: three lags of all returns; logs of EWMA variances and of extra series."""
    d, p = series(*names, *extra)
    k = len(names)
    r = 100 * np.diff(np.log(p[:, :k]), axis=0)
    t = np.arange(22, len(r))
    lags = np.concatenate([r[t - i] for i in (1, 2, 3)], axis=1)
    v = [np.log(ewma(r[:, 0] ** 2, lam)) for lam in (.8, .94, .985)] + [np.log(ewma((r ** 2).mean(axis=1), .94))] + [2 * np.log(p[1:, k + j]) for j in range(len(extra))]
    return d[1:][t], r[t, 0], lags, np.stack(v, axis=1)[t - 1], r[:, 0], t


def garch(y, n, last):
    """One-step variance forecasts for the times n, ..., last - 1 with parameters estimated from y[:n]."""
    w, a, b = arch_model(y[:n], mean="Zero", vol="GARCH", p=1, q=1, rescale=False).fit(disp="off", show_warning=False).params
    h = np.empty(last)
    h[0] = y[:n].var()
    for s in range(1, last):
        h[s] = w + a * y[s - 1] ** 2 + b * h[s - 1]
    return h


def variance_network(x, z, u, seed=2026):
    """Gaussian likelihood network; variance for the inputs u, mean of the log variances of 10 networks."""
    m, s = x.mean(axis=0), x.std(axis=0)
    q = z.var()
    g = train(np.clip((x - m) / s, -6, 6), z[:, None] ** 2 / q, gauss, (x.shape[1], 10, 1), members=10, steps=60, batch=128, rate=.003, patience=8, seed=seed)
    return q * np.exp(g(np.clip((u - m) / s, -6, 6)).mean(axis=0)[:, 0])


def task(year):
    d, z, lags, mem, y, t = data()
    yr = d.astype("datetime64[Y]").astype(int) + 1970
    a, b = yr < year, yr == year
    m, s, c = lags[a].mean(axis=0), lags[a].std(axis=0), z[a].std()
    X = np.clip((lags - m) / s, -6, 6)
    ls = lambda target: (lambda g: lambda i: g(X[i]).mean(axis=0)[:, 0])(train(X[a], target[:, None], square, (9, 10, 1), members=10, steps=60, batch=128, rate=.003, patience=8))
    f, g = ls(z[a] / c), ls((z[a] / c) ** 2)
    e = ls((z[a] / c - f(a)) ** 2)
    both = np.c_[lags, mem]
    h = garch(y, t[a][-1] + 1, t[b][-1] + 1)[t[b]]
    return c ** 2 * np.c_[g(b) - f(b) ** 2, e(b)], variance_network(lags[a], z[a], lags[b]), variance_network(both[a], z[a], both[b]), h


def main():
    from concurrent.futures import ProcessPoolExecutor
    plt = pyplot()
    d, z, *_ = data()
    years = range(FIRST, 2027)
    with ProcessPoolExecutor(max_workers=8) as pool:
        r = list(pool.map(task, years))
    V = np.c_[np.concatenate([a[0] for a in r]), np.concatenate([a[1] for a in r]), np.concatenate([a[2] for a in r]), np.concatenate([a[3] for a in r])]
    k = d >= np.datetime64(f"{FIRST}-01-01")
    y2, day = z[k] ** 2, d[k]
    floor = .1 * np.median(V[:, 4])
    out, loss = {"n": len(y2), "first": str(day[0]), "last": str(day[-1]), "floor": float(floor)}, {}
    for j, m in enumerate(MODELS):
        v = np.maximum(V[:, j], floor)
        loss[m] = np.log(v) + y2 / v
    for j, m in enumerate(MODELS):
        v = np.maximum(V[:, j], floor)
        out[m] = {"negative": float(100 * (V[:, j] <= 0).mean()), "loss": float(loss[m].mean()), "dm": float(diebold_mariano(loss[m], loss["GARCH"])) if m != "GARCH" else np.nan, "ratio": float(y2.mean() / v.mean()),
                  "corr": float(np.corrcoef(np.log(v), np.log(np.maximum(V[:, 4], floor)))[0, 1])}
    write(OUTPUT / "SFEnnarch.csv", ["estimator", "negative_in_percent", "gaussian_loss", "dm_against_garch", "realised_over_forecast"], [(m, *(out[m][q] for q in ("negative", "loss", "dm", "ratio"))) for m in MODELS])
    fig, ax = plt.subplots(2, 1, figsize=(6.2, 3.8), sharex=True, layout="constrained")
    ax[0].plot(day, z[k], color=GREY, lw=.4)
    ax[0].set_ylabel("return in %")
    for j, c, l, w in ((2, BLUE, "network, three lags", .5), (3, RED, "network with memory", .9), (4, "black", "GARCH(1,1)", .7)):
        ax[1].plot(day, np.sqrt(V[:, j]), color=c, lw=w, label=l)
    ax[1].set(ylabel="volatility in %", ylim=(0, 9))
    ax[1].legend(frameon=False, fontsize=8, ncols=3)
    save(fig, OUTPUT / "SFEnnarch")
    return out


if __name__ == "__main__":
    for k, v in main().items():
        print(k, v)
