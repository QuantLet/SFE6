"""Out-of-sample variance forecasts for the DAX and the S&P 500 under QLIKE loss (Section 13.3.3, Table 13.5).

DAX: daily log returns in percent, December 2005 - November 2026 (EODHD). S&P 500: closing values, January 2017 - November 2026,
with the VIX of the same day (FRED, SP500 and VIXCLS). Target: realised variance of the next h = 1, 5, 22 days, computed from
daily returns, RV = r_{t+1}^2 + ... + r_{t+h}^2. Moving estimation window of 1000 returns, re-estimated every 20 days. Forecasts:
  HIST    mean of the last 250 squared returns                     EWMA    exponential smoothing, weight 0.94
  GARCH   GARCH(1,1), zero mean, Gaussian QML                      TGARCH  the same with the threshold term of GJR
  HAR     OLS of RV/h on r_t^2 and the means of the last 5 and 22 squared returns, estimated with windows ending at t
  VIX     (S&P 500 only) c VIX_t^2, c = ratio of the means of RV/h and VIX^2 in the estimation window
QLIKE loss log f + RV/f; Diebold-Mariano statistics against GARCH with a Newey-West variance, h - 1 + 5 lags.
HAR forecasts below the smallest or above the largest fitted target of the window are replaced by the mean of the window.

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
    raw = {}
    with (OUTPUT / "observations.csv").open() as f:
        for r in csv.DictReader(f):
            raw.setdefault(r["series"], {})[r["date"]] = float(r["value"])
    days = sorted(raw["SP500"])
    out = {"DAX": (np.array(sorted(raw["DAX"])[1:]), 100 * np.diff(np.log([raw["DAX"][k] for k in sorted(raw["DAX"])])), None)}
    known = [k for k in days if k in raw["VIXCLS"]]
    assert len(days) - len(known) <= 2, len(days) - len(known)
    last, vix = np.nan, []
    for k in days[1:]:
        last = raw["VIXCLS"].get(k, last)
        vix.append(last)
    out["S&P 500"] = (np.array(days[1:]), 100 * np.diff(np.log([raw["SP500"][k] for k in days])), np.array(vix) ** 2 / 252)
    return out


def fit(task):
    y, o = task
    r = arch_model(y, mean="Zero", vol="GARCH", p=1, o=o, q=1, dist="normal", rescale=False).fit(disp="off", show_warning=False)
    v = [float(x) for x in r.params]
    return v if o else [v[0], v[1], 0., v[2]]


def newey_west(x, lags):
    z, n = x - x.mean(), len(x)
    return (z @ z + 2 * sum((1 - k / (lags + 1)) * (z[k:] @ z[:-k]) for k in range(1, lags + 1))) / n


def main():
    data, out, table = load(), {}, []
    jobs = [(s, o, j) for s, (d, y, v) in data.items() for o in (0, 1) for j in range(WINDOW, len(y), STEP)]
    with ProcessPoolExecutor(max_workers=4) as pool:
        est = dict(zip(jobs, pool.map(fit, [(data[s][1][j - WINDOW:j], o) for s, o, j in jobs], chunksize=10)))
    for s, (d, y, vix) in data.items():
        n, r2 = len(y), y ** 2
        c1 = np.r_[0., np.cumsum(r2)]
        mean = lambda t, k: (c1[t] - c1[t - k]) / k  # mean of the last k squared returns, t returns known
        for h in HORIZONS:
            t = np.arange(WINDOW, n - h + 1)
            target = c1[t + h] - c1[t]
            f = {"HIST": h * mean(t, 250)}
            start = r2[:250].mean()
            f["EWMA"] = h * np.r_[start, lfilter([1 - LAMBDA], [1., -LAMBDA], r2, zi=[LAMBDA * start])[0]][t]
            for o, name in ((0, "GARCH"), (1, "TGARCH")):
                g = np.empty(len(t))
                for j in range(WINDOW, n - h + 1, STEP):
                    w, a, am, b = est[s, o, j]
                    k = np.arange(j, min(j + STEP, n - h + 1))
                    first = r2[j - WINDOW:j].mean()
                    s2 = np.r_[first, lfilter([1.], [1., -b], w + (a + am * (y[j - WINDOW:k[-1]] < 0)) * r2[j - WINDOW:k[-1]], zi=[b * first])[0]]
                    nxt = s2[k - (j - WINDOW)]
                    c = a + am / 2 + b
                    m = np.arange(h)
                    g[k - WINDOW] = [np.sum(w * np.cumsum(np.r_[0., c ** m])[:h] + c ** m * x) for x in nxt]
                f[name] = g
            har, vx = np.empty(len(t)), np.empty(len(t))
            X = lambda u: np.column_stack([np.ones(len(u)), r2[u - 1], mean(u, 5), mean(u, 22)])
            for j in range(WINDOW, n - h + 1, STEP):
                u = np.arange(max(j - WINDOW, 22), j - h + 1)  # targets of the regression end at j
                z = (c1[u + h] - c1[u]) / h
                beta, *_ = np.linalg.lstsq(X(u), z, rcond=None)
                k = np.arange(j, min(j + STEP, n - h + 1))
                p = X(k) @ beta
                bad = (p < z.min()) | (p > z.max())
                har[k - WINDOW] = h * np.where(bad, z.mean(), p)
                if vix is not None:
                    vx[k - WINDOW] = h * vix[k - 1] * z.mean() / vix[u - 1].mean()
            f["HAR"] = har
            if vix is not None:
                f["VIX"] = vx
            loss = {k: np.log(v) + target / v for k, v in f.items()}
            for k, v in f.items():
                diff = loss[k] - loss["GARCH"]
                res = {"qlike": float(loss[k].mean()), "diff": float(diff.mean()), "mse": float(np.mean((target - v) ** 2)), "bias": float(v.mean() / target.mean()),
                       "dm": float(diff.mean() / np.sqrt(newey_west(diff, h + 4) / len(diff))) if k != "GARCH" else np.nan, "n": len(t), "start": str(d[WINDOW])}
                out[s, h, k] = res
                table.append([s, h, k, res["n"], *(round(res[q], 6) for q in ("qlike", "diff", "dm", "mse", "bias"))])
    with (OUTPUT / "SFEvolForecast.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["series", "horizon", "model", "forecasts", "qlike", "difference_to_garch", "dm", "mse", "mean_forecast_over_mean_target"])
        w.writerows(table)
    return out


if __name__ == "__main__":
    for k, v in main().items():
        print(k, {a: round(b, 4) if isinstance(b, float) else b for a, b in v.items()})
