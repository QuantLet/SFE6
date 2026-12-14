"""Daily realised volatility of bitcoin from 5-minute returns.

BTCUSDT 5-minute closes on Binance (public market-data API), 27 August to 25 November 2026, UTC days.
For each day t the realised variance is the sum of the M = 288 squared 5-minute log returns,
RV_t = sum_j r_{t,j}^2, and the annualised realised volatility is sqrt(365 RV_t). It is compared with the
squared daily (close-to-close) return and with realised variances from coarser sampling grids.

Author: Daniel Traian Pele
"""
import csv
import datetime as dt
from math import sqrt
from pathlib import Path

import numpy as np

OUTPUT = Path(__file__).resolve().parent


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    with (OUTPUT / "observations.csv").open() as data:
        rows = [(r["time_utc"], float(r["close"])) for r in csv.DictReader(data)]
    days = sorted({t[:10] for t, _ in rows})
    P = np.log(np.array([p for _, p in rows])).reshape(len(days), 288)
    assert len(rows) == 288 * len(days)
    # last close of the previous day opens each day, so the 288 returns cover 00:00-24:00 UTC
    prev = np.r_[np.nan, P[:-1, -1]]
    full = np.column_stack([prev, P])[1:]                       # the first day has no previous close
    days = days[1:]
    def rv(step):
        x = full[:, ::step]
        return (np.diff(x, axis=1) ** 2).sum(axis=1)
    rv5, rv30, rv60, rv1d = rv(1), rv(6), rv(12), rv(288)
    ann = lambda v: 100 * np.sqrt(365 * v)
    with (OUTPUT / "SFErealizedVol.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["date", "RV_5min", "RV_30min", "RV_60min", "squared_daily_return", "realised_vol_5min_pct"])
        writer.writerows([[d, f"{a:.8f}", f"{b:.8f}", f"{c:.8f}", f"{e:.8f}", round(f, 3)]
                          for d, a, b, c, e, f in zip(days, rv5, rv30, rv60, rv1d, ann(rv5))])
    x = [dt.date.fromisoformat(d) for d in days]
    fig, ax = plt.subplots(figsize=(5.5, 2.95), layout="constrained")
    ax.spines[["top", "right"]].set_visible(False)
    ax.plot(x, ann(rv1d), color="#E84A00", lw=.8, alpha=.8, label=r"From the daily return, $|R_t|\sqrt{365}$")
    ax.plot(x, ann(rv5), color="#BA007C", lw=1.2, label=r"Realised volatility $\sqrt{365\,\{Y\}_t}$, 5-minute returns")
    ax.axhline(ann(rv5.mean()), color="#0057D9", ls="--", lw=1, label="Mean over the window")
    ax.set(ylabel="Annualised volatility (%)", xlim=(x[0], x[-1]))
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    fig.legend(loc="outside lower center", ncols=2, frameon=False, fontsize=8)
    fig.savefig(OUTPUT / "SFErealizedVol.pdf", transparent=True, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(OUTPUT / "SFErealizedVol.png", dpi=180, transparent=True)
    plt.close(fig)
    k = int(np.argmax(rv5))
    return {"n_days": len(days), "first": days[0], "last": days[-1], "vol5": ann(rv5.mean()), "vol30": ann(rv30.mean()),
            "vol60": ann(rv60.mean()), "vol1d": ann(rv1d.mean()), "max_vol": ann(rv5[k]), "max_day": days[k],
            "min_vol": ann(rv5.min()), "sd_ratio_rv": np.std(ann(rv5)) / np.std(ann(rv1d)),
            "start_price": float(np.exp(P[0, 0])), "end_price": float(np.exp(P[-1, -1]))}


if __name__ == "__main__":
    print(main())
