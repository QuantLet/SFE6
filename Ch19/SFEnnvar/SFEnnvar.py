"""Value at Risk with neural networks: backtest for BMW and the S&P 500 (Section 19.6, Table 19.5, Figure 19.22).

Quantiles of the return at the levels 1% and 5%, one day ahead, 2008 - November 2026, parameters re-estimated every year with all past data.
  GARCH, normal        GARCH(1,1) with normal innovations
  GARCH, empirical     the same with the empirical quantile of the standardised returns
  network, normal      variance network with memory (SFEnnarch) and normal innovations
  network, empirical   the same with the empirical quantile
  linear quantile      linear quantile regression with the inputs of the network
  quantile network     network whose output is the quantile, check loss
Inputs: three lags of the returns, exponentially weighted variances; for the S&P 500 also the VIX.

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
sys.path.insert(0, str(OUTPUT.parent / "SFEnnarch"))
from scipy.stats import chi2, norm  # noqa: E402

from SFEnnarch import data, garch, variance_network  # noqa: E402
from SFEnnfit import BLUE, GREY, RED, diebold_mariano, pyplot, save, train, write  # noqa: E402

FIRST, ALPHAS = 2008, (.01, .05)
SETS = {"BMW": (("BMW", "MBG", "VOW"), ()), "S&P 500": (("GSPC",), ("VIX",))}
MODELS = ("GARCH, normal", "GARCH, empirical", "network, normal", "network, empirical", "linear quantile", "quantile network")


def check(alpha):
    return lambda y, z: ((z - y) * (alpha - (z < y).double()))[..., 0]


def task(a):
    name, year = a
    d, z, lags, mem, y, t = data(*SETS[name])
    yr = d.astype("datetime64[Y]").astype(int) + 1970
    p, q = yr < year, yr == year
    vol = np.exp(mem / 2)
    X = np.c_[lags, mem]
    h = np.sqrt(garch(y, t[p][-1] + 1, t[q][-1] + 1)[t[p | q]])
    s = np.sqrt(variance_network(X[p], z[p], X[p | q]))
    n, c = p.sum(), z[p].std()
    U = np.c_[lags, vol]
    m, w = U[p].mean(axis=0), U[p].std(axis=0)
    U = np.clip((U - m) / w, -6, 6)
    out = []
    for al in ALPHAS:
        z0 = norm.ppf(al)
        res = [h[n:] * z0, h[n:] * np.quantile(z[p] / h[:n], al), s[n:] * z0, s[n:] * np.quantile(z[p] / s[:n], al)]
        start = float(np.quantile(z[p] / c, al))
        for sizes in ((U.shape[1], 1), (U.shape[1], 10, 1)):
            g = train(U[p], z[p, None] / c, check(al), sizes, members=10, steps=80, batch=128, rate=.003, patience=8, output_bias=start)
            res.append(c * g(U[q]).mean(axis=0)[:, 0])
        out.append(np.stack(res, axis=1))
    return name, year, d[q], z[q], np.stack(out)


def coverage(n1, n, al):
    f = n1 / n
    l0, l1 = n1 * np.log(al) + (n - n1) * np.log(1 - al), n1 * np.log(f) + (n - n1) * np.log(1 - f)
    return float(chi2.sf(2 * (l1 - l0), 1))


def main():
    from concurrent.futures import ProcessPoolExecutor
    plt = pyplot()
    jobs = [(s, y) for s in SETS for y in range(FIRST, 2027)]
    with ProcessPoolExecutor(max_workers=8) as pool:
        r = list(pool.map(task, jobs))
    out, rows, keep = {}, [], {}
    for s in SETS:
        q = [a for a in r if a[0] == s]
        day, z, V = np.concatenate([a[2] for a in q]), np.concatenate([a[3] for a in q]), np.concatenate([a[4] for a in q], axis=1)
        keep[s] = day, z, V
        out[s] = {"n": len(z), "first": str(day[0]), "last": str(day[-1])}
        for i, al in enumerate(ALPHAS):
            loss = [(z - V[i, :, j]) * (al - (z < V[i, :, j])) for j in range(6)]
            for j, m in enumerate(MODELS):
                hit = z < V[i, :, j]
                o = {"N": int(hit.sum()), "p": coverage(hit.sum(), len(z), al), "loss": float(100 * loss[j].mean()), "dm": float(diebold_mariano(loss[j], loss[1])) if j != 1 else np.nan}
                out[s, al, m] = o
                rows.append((s, al, m, *o.values()))
    write(OUTPUT / "SFEnnvar.csv", ["series", "alpha", "model", "exceedances", "p_coverage", "check_loss_x100", "dm_against_garch_empirical"], rows)
    day, z, V = keep["S&P 500"]
    k = (day >= np.datetime64("2019-07-01")) & (day <= np.datetime64("2022-12-31"))
    fig, ax = plt.subplots(figsize=(6.2, 2.8), layout="constrained")
    ax.plot(day[k], z[k], ".", color=GREY, ms=2)
    ax.plot(day[k], V[0, k, 1], "--", color=BLUE, lw=.9, label="GARCH, empirical")
    ax.plot(day[k], V[0, k, 5], color=RED, lw=.9, label="quantile network")
    ax.set(ylabel="return and VaR in %", ylim=(-16, 10))
    ax.legend(frameon=False, fontsize=8, ncols=2)
    save(fig, OUTPUT / "SFEnnvar")
    return out


if __name__ == "__main__":
    for k, v in main().items():
        print(k, v)
