"""Forecasts of the exchange rate JPY/USD with neural networks: levels against returns (Section 19.4, Table 19.1, Figure 19.17).

Daily rates, January 1996 - November 2026, p = 3 lags. As in the fifth edition a network is trained with the levels until 15 March 2013 and
then applied to the following years. The other models forecast the log return and are re-estimated every year with all past data.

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
from SFEnnfit import BLUE, GREY, RED, diebold_mariano, pyplot, save, series, train, write  # noqa: E402

P, SPLIT = 3, np.datetime64("2013-03-15")


def square(y, z):
    return ((y - z) ** 2)[..., 0]


def main():
    plt = pyplot()
    d, s = series("JPY")
    s = s[:, 0]
    r = 100 * np.diff(np.log(s))                                    # r[t] belongs to day d[t + 1]
    n = len(s)
    t = np.arange(P, n - 1)                                         # day of the forecast; the target is day t + 1
    L = np.stack([s[t - i] for i in range(P)], axis=1)
    X = np.stack([r[t - 1 - i] for i in range(P)], axis=1)
    z, day = r[t], d[t + 1]
    old = day <= SPLIT
    m, sd = s[d <= SPLIT].mean(), s[d <= SPLIT].std()
    net = train((L[old] - m) / sd, (s[t + 1][old, None] - m) / sd, square, (P, 10, 1), members=20, steps=150, batch=128, valid=.1, patience=15)
    level = m + sd * net((L - m) / sd).mean(axis=0)[:, 0]
    f = {"random walk": np.zeros(len(t)), "network, levels": 100 * np.log(level / s[t]), "AR(3), returns": np.zeros(len(t)), "network, returns": np.zeros(len(t))}
    test = np.flatnonzero(day > SPLIT)
    years = np.unique(day[test].astype("datetime64[Y]"))
    for y in years:
        k = test[day[test].astype("datetime64[Y]") == y]
        a = np.arange(k[0])
        A = np.c_[np.ones(len(a)), X[a]]
        f["AR(3), returns"][k] = np.c_[np.ones(len(k)), X[k]] @ np.linalg.lstsq(A, z[a], rcond=None)[0]
        q = z[a].std()
        g = train(X[a] / q, z[a, None] / q, square, (P, 10, 1), members=20, steps=100, patience=8)
        f["network, returns"][k] = q * g(X[k] / q).mean(axis=0)[:, 0]
    out = {"n_test": len(test), "first": str(day[test[0]]), "last": str(day[-1]), "max_train": float(s[d <= SPLIT].max()), "min_train": float(s[d <= SPLIT].min()), "max_test": float(s[d > SPLIT].max()),
           "level_max": float(level.max()), "old_r2_levels": float(1 - ((s[t + 1][old] - level[old]) ** 2).mean() / s[t + 1][old].var())}
    rows, z0 = [], z[test]
    for name, v in f.items():
        e = (z0 - v[test]) ** 2
        hit = np.mean(np.sign(v[test][z0 != 0]) == np.sign(z0[z0 != 0])) if v[test].any() else np.nan
        early = day[test] <= np.datetime64("2017-05-31")
        rows.append((name, float(np.sqrt(e.mean())), float(1 - e.mean() / (z0 ** 2).mean()), float(diebold_mariano(e, z0 ** 2)) if v[test].any() else np.nan, float(hit), float(np.sqrt(e[early].mean())), float(np.sqrt(e[~early].mean()))))
        out[name] = dict(zip(("rmse", "r2", "dm", "hit", "rmse_early", "rmse_late"), rows[-1][1:]))
    write(OUTPUT / "SFEnnjpyusd.csv", ["model", "rmse", "r2_out_of_sample", "dm", "hit_rate", "rmse_until_May_2017", "rmse_after"], rows)
    fig, ax = plt.subplots(figsize=(6.2, 2.6), layout="constrained")
    ax.plot(d, s, color=GREY, lw=.9, label="JPY/USD")
    ax.plot(day, level, color=BLUE, lw=.8, label="forecast of the network for the levels")
    ax.axvline(SPLIT, color=RED, ls="--", lw=.9)
    ax.axhline(out["max_train"], color=RED, ls=":", lw=.8)
    ax.set_ylabel("JPY per USD")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    save(fig, OUTPUT / "SFEnnjpyusd")
    return out


if __name__ == "__main__":
    for k, v in main().items():
        print(k, v)
