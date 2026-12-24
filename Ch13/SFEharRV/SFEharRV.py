"""HAR regressions with realised variances of bitcoin against GARCH models of daily returns (Section 13.3.3, Table 13.6).

BTC/USDT, UTC days, 3 January 2018 - 30 November 2026 (Binance). The market never closes, so that the realised variance, the sum of
the 288 squared 5-minute log returns, refers to the same 24 hours as the daily return. Percent units. Targets: the realised
variance of the next h = 1, 5, 22 days. Moving window of 1000 days, re-estimated every 20 days, as in SFEvolForecast. Forecasts:
  GARCH, TGARCH   daily returns, zero mean, Gaussian QML
  HAR-r2          HAR regression in which regressors and target are squared daily returns
  EWMA-RV         exponential smoothing of the realised variances, weight 0.94
  HAR-RV          OLS of the mean realised variance of the next h days on the last value and the means of 5 and 22 days
  HAR-log         the same regression in logs, forecast exp(fit + s2/2)
GARCH and HAR-r2 forecast the variance of the daily return. To separate the level from the dynamics they are multiplied by the
ratio of the means of RV and r^2 in the estimation window. QLIKE loss; Diebold-Mariano statistics against GARCH, Newey-West
variance with h + 4 lags. Robustness: the same losses with the squared daily returns as target, without the level factor.

Author: Daniel Traian Pele
"""
import csv
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
from arch import arch_model
from scipy.signal import lfilter

OUTPUT = Path(__file__).resolve().parent
WINDOW, STEP, HORIZONS, LAMBDA = 1000, 20, (1, 5, 22), .94


def load():
    with (OUTPUT / "observations.csv").open() as f:
        rows = list(csv.DictReader(f))
    y = 100 * np.diff(np.log([float(r["close"]) for r in rows]))
    return np.array([r["date"] for r in rows[1:]]), y, 1e4 * np.array([float(r["realised_variance_5min"]) for r in rows[1:]]), np.array([int(r["bars"]) for r in rows[1:]])


def fit(task):
    y, o = task
    r = arch_model(y, mean="Zero", vol="GARCH", p=1, o=o, q=1, rescale=False).fit(disp="off", show_warning=False)
    v = [float(x) for x in r.params]
    return v if o else [v[0], v[1], 0., v[2]]


def newey_west(x, lags):
    z, n = x - x.mean(), len(x)
    return (z @ z + 2 * sum((1 - k / (lags + 1)) * (z[k:] @ z[:-k]) for k in range(1, lags + 1))) / n


def har(x, j, k, h, log=False):
    """Forecast of the sum of the next h values made at the times k, estimated with the window that ends at j."""
    c = np.r_[0., np.cumsum(x)]
    mean = lambda t, m: (c[t] - c[t - m]) / m
    g = np.log if log else (lambda v: v)
    X = lambda t: np.column_stack([np.ones(len(t)), g(x[t - 1]), g(mean(t, 5)), g(mean(t, 22))])
    u = np.arange(max(j - WINDOW, 22), j - h + 1)
    z = g((c[u + h] - c[u]) / h)
    b, *_ = np.linalg.lstsq(X(u), z, rcond=None)
    p = X(k) @ b
    if log:
        return h * np.exp(p + np.var(z - X(u) @ b) / 2), 0
    bad = (p < z.min()) | (p > z.max())
    return h * np.where(bad, z.mean(), p), int(bad.sum())


def main():
    d, y, rv, bars = load()
    n, r2 = len(y), y ** 2
    ends = list(range(WINDOW, n, STEP))
    jobs = [(o, j) for o in (0, 1) for j in ends]
    with ProcessPoolExecutor(max_workers=4) as pool:
        est = dict(zip(jobs, pool.map(fit, [(y[j - WINDOW:j], o) for o, j in jobs], chunksize=10)))
    crv, cr2 = np.r_[0., np.cumsum(rv)], np.r_[0., np.cumsum(r2)]
    ew = np.r_[rv[:250].mean(), lfilter([1 - LAMBDA], [1., -LAMBDA], rv, zi=[LAMBDA * rv[:250].mean()])[0]]
    out = {"info": {"n": n, "first": str(d[0]), "last": str(d[-1]), "start": str(d[WINDOW]), "level": float(rv.mean() / r2.mean()),
                    "incomplete": int((bars < 288).sum()), "min_bars": int(bars.min()), "vol": float(np.sqrt(365 * rv.mean())),
                    "acf_rv": float(np.corrcoef(np.log(rv[1:]), np.log(rv[:-1]))[0, 1]), "acf_r2": float(np.corrcoef(r2[1:], r2[:-1])[0, 1]), "acf_rv_raw": float(np.corrcoef(rv[1:], rv[:-1])[0, 1])}}
    table = []
    for h in HORIZONS:
        t = np.arange(WINDOW, n - h + 1)
        f = {k: np.empty(len(t)) for k in ("GARCH", "TGARCH", "HAR-r2", "EWMA-RV", "HAR-RV", "HAR-log")}
        level, replaced = np.empty(len(t)), 0
        f["EWMA-RV"] = h * ew[t]
        for j in range(WINDOW, n - h + 1, STEP):
            k = np.arange(j, min(j + STEP, n - h + 1))
            i = k - WINDOW
            level[i] = rv[j - WINDOW:j].mean() / r2[j - WINDOW:j].mean()
            for o, name in ((0, "GARCH"), (1, "TGARCH")):
                w, a, am, b = est[o, j]
                first = r2[j - WINDOW:j].mean()
                s2 = np.r_[first, lfilter([1.], [1., -b], w + (a + am * (y[j - WINDOW:k[-1]] < 0)) * r2[j - WINDOW:k[-1]], zi=[b * first])[0]]
                c, m = a + am / 2 + b, np.arange(h)
                f[name][i] = [np.sum(w * np.cumsum(np.r_[0., c ** m])[:h] + c ** m * x) for x in s2[k - (j - WINDOW)]]
            f["HAR-r2"][i], _ = har(r2, j, k, h)
            f["HAR-RV"][i], bad = har(rv, j, k, h)
            f["HAR-log"][i], _ = har(rv, j, k, h, log=True)
            replaced += bad
        for target, x in (("RV", crv[t + h] - crv[t]), ("r2", cr2[t + h] - cr2[t])):
            # level factor: daily-return models -> RV target, RV models -> squared-return target
            g = {k: v * (level if k in ("GARCH", "TGARCH", "HAR-r2") and target == "RV" else 1 / level if k not in ("GARCH", "TGARCH", "HAR-r2") and target == "r2" else 1.) for k, v in f.items()}
            loss = {k: np.log(v) + x / v for k, v in g.items()}
            raw = np.log(f["GARCH"]) + x / f["GARCH"]
            for k, v in g.items():
                diff = loss[k] - loss["GARCH"]
                half = len(t) // 2
                res = {"qlike": float(loss[k].mean()), "diff": float(diff.mean()), "diff1": float(diff[:half].mean()), "diff2": float(diff[half:].mean()),
                       "dm": float(diff.mean() / np.sqrt(newey_west(diff, h + 4) / len(diff))) if k != "GARCH" else np.nan, "bias": float(v.mean() / x.mean()),
                       "n": len(t), "replaced": replaced, "raw_garch": float(raw.mean()),
                       "r2log": float(np.corrcoef(np.log(v), np.log(np.maximum(x, 1e-12)))[0, 1] ** 2)}
                out[target, h, k] = res
                table.append([target, h, k, len(t), *(round(res[q], 6) for q in ("qlike", "diff", "dm", "bias"))])
    with (OUTPUT / "SFEharRV.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["target", "horizon", "model", "forecasts", "qlike", "difference_to_garch", "dm", "mean_forecast_over_mean_target"])
        w.writerows(table)
    return out


if __name__ == "__main__":
    for k, v in main().items():
        print(k, {a: round(b, 4) if isinstance(b, float) else b for a, b in v.items()})
