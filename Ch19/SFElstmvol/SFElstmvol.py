"""Forecasts of the realised variance of bitcoin with HAR regression, feedforward and LSTM networks (Section 19.4, Table 19.2, Figure 19.18).

Realised variances from 5-minute returns, BTC/USDT, January 2018 - November 2026 (Binance), the data of SFEharRV in Chapter 13. All models
forecast the logarithm of the mean realised variance of the next h = 1 and 5 days. They are re-estimated every year from 2021 with all past
data; forecasts of the level use the factor exp(s^2 / 2). Networks: mean of 20 networks, early stopping with the last 20% of the sample.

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
sys.path.insert(0, str(OUTPUT.parent / "SFEvanishing"))
import csv  # noqa: E402

from SFEnnfit import BLUE, GREY, RED, diebold_mariano, forward, network, pyplot, save, train, write  # noqa: E402
from SFEvanishing import lstm, start_lstm  # noqa: E402

LAGS, FIRST = 22, 2021
MODELS = ("HAR, logs", "linear, 22 lags", "network, HAR variables", "network, 22 lags", "LSTM", "mean of the five")


def square(y, z):
    return ((y - z) ** 2)[..., 0]


def task(a):
    model, h, year = a
    with (OUTPUT / "observations.csv").open() as f:
        rows = list(csv.DictReader(f))
    rv = 1e4 * np.array([float(r["realised_variance_5min"]) for r in rows])
    day = np.array([r["date"] for r in rows], "datetime64[D]")
    x, c, n = np.log(rv), np.r_[0., np.cumsum(rv)], len(rv)
    t = np.arange(LAGS, n - h + 1)                                  # forecast made after day t - 1 for the days t, ..., t + h - 1
    target = np.log((c[t + h] - c[t]) / h)
    y = day[t].astype("datetime64[Y]").astype(int) + 1970
    test = np.flatnonzero(y == year)
    past = np.arange(test[0] - h + 1)                               # the target of the training sample is known at the first forecast
    lags = np.stack([x[t - i] for i in range(1, LAGS + 1)], axis=1)
    har = np.stack([x[t - 1], np.log((c[t] - c[t - 5]) / 5), np.log((c[t] - c[t - 22]) / 22)], axis=1)
    m, s = x[: t[past[-1]]].mean(), x[: t[past[-1]]].std()
    z = (target[past] - m) / s
    if model in MODELS[:2]:
        u = ((har if model == MODELS[0] else lags) - m) / s
        b = np.linalg.lstsq(np.c_[np.ones(len(past)), u[past]], z, rcond=None)[0]
        g = lambda i: np.c_[np.ones(len(i)), u[i]] @ b
    else:
        if model == "LSTM":
            u, sizes, net = ((lags[:, ::-1] - m) / s)[..., None].copy(), (1, 10, 1), (start_lstm, lstm)
        else:
            u = ((har if "HAR" in model else lags) - m) / s
            sizes, net = (u.shape[1], 10, 1), (network, forward)
        p = train(u[past], z[:, None], square, sizes, members=20, steps=60, batch=64, rate=.005, patience=6, model=net)
        g = lambda i: p(u[i]).mean(axis=0)[:, 0]
    e = z - g(past)
    f = m + s * g(test)
    return model, h, year, day[t[test]], f, f + s * s * e.var() / 2, target[test]


def main():
    from concurrent.futures import ProcessPoolExecutor
    plt = pyplot()
    jobs = [(m, h, y) for m in ("LSTM", *MODELS[:4]) for h in (1, 5) for y in range(FIRST, 2027)]
    with ProcessPoolExecutor(max_workers=8) as pool:
        res = {r[:3]: r[3:] for r in pool.map(task, jobs)}
    out, rows, F = {}, [], {}
    for h in (1, 5):
        cat = lambda m, i: np.concatenate([res[m, h, y][i] for y in range(FIRST, 2027)])
        z = cat(MODELS[0], 3)
        logs, level = {m: cat(m, 1) for m in MODELS[:5]}, {m: cat(m, 2) for m in MODELS[:5]}
        logs[MODELS[5]], level[MODELS[5]] = np.mean(list(logs.values()), axis=0), np.mean(list(level.values()), axis=0)
        for m in MODELS:
            e = (z - logs[m]) ** 2
            q = np.exp(z - level[m]) - (z - level[m]) - 1            # QLIKE loss
            if m == MODELS[0]:
                e0, q0 = e, q
            base = m == MODELS[0]
            rows.append((h, m, len(z), float(1 - e.mean() / ((z - z.mean()) ** 2).mean()), float(np.sqrt(e.mean())), np.nan if base else float(diebold_mariano(e, e0, h + 4)), float(q.mean()), np.nan if base else float(diebold_mariano(q, q0, h + 4))))
            out[h, m] = {"dm_linear": float(diebold_mariano(e, (z - logs[MODELS[1]]) ** 2, h + 4)) if m != MODELS[1] else np.nan, "dmq_linear": float(diebold_mariano(q, np.exp(z - level[MODELS[1]]) - (z - level[MODELS[1]]) - 1, h + 4)) if m != MODELS[1] else np.nan}
            out[h, m] |= dict(zip(("n", "r2", "rmse", "dm", "qlike", "dmq"), rows[-1][2:]))
        F[h] = (cat(MODELS[0], 0), z, logs)
    write(OUTPUT / "SFElstmvol.csv", ["h", "model", "n", "r2", "rmse_log", "dm_log", "qlike", "dm_qlike"], rows)
    d, z, logs = F[1]
    k = d >= np.datetime64("2026-01-01")
    fig, ax = plt.subplots(figsize=(6.2, 2.4), layout="constrained")
    vol = lambda v: np.sqrt(365 * np.exp(v[k]))
    ax.plot(d[k], vol(z), ".", color=GREY, ms=2.5, label="realised volatility")
    ax.plot(d[k], vol(logs[MODELS[1]]), "--", color=BLUE, lw=1, label="linear, 22 lags")
    ax.plot(d[k], vol(logs["LSTM"]), color=RED, lw=1, label="LSTM")
    ax.set_ylabel("volatility in % p.a.")
    ax.legend(frameon=False, fontsize=8, ncols=3)
    save(fig, OUTPUT / "SFElstmvol")
    return out


if __name__ == "__main__":
    for k, v in main().items():
        print(k, v)
