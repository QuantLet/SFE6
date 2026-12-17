"""Does volatility accumulate over the weekend? Daily log-return volatility by weekday.

S&P 500 (FRED series SP500, 30 December 2016 to 25 November 2026): a Monday return spans Friday to
Monday, three calendar days. If the log price were a Wiener process in calendar time, its variance
would be three times that of a one-day return and its standard deviation sqrt(3) = 1.73 times as large.
Bitcoin (EODHD BTC-USD.CC, 1 January 2019 to 25 November 2026) trades every day, so we can compare
weekend days with weekdays directly.

Author: Daniel Traian Pele
"""
import csv
import datetime as dt
from math import log, sqrt
from pathlib import Path

import numpy as np

OUTPUT = Path(__file__).resolve().parent
DAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")


def history(series):
    with (OUTPUT / "observations.csv").open() as data:
        rows = [(dt.date.fromisoformat(r["date"]), float(r["value"])) for r in csv.DictReader(data)
                if r["series"] == series and r["value"] not in ("", ".")]
    return sorted(rows)


def returns(series):
    h = history(series)
    return [(b[0], (b[0] - a[0]).days, log(b[1] / a[1])) for a, b in zip(h, h[1:])]


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    spx = returns("SP500")
    one = np.array([r for d, g, r in spx if g == 1])
    wkd = np.array([r for d, g, r in spx if g == 3 and d.weekday() == 0])
    by_day_spx = [np.std([r for d, g, r in spx if d.weekday() == k and (g == 1 or (k == 0 and g == 3))], ddof=1)
                  for k in range(5)]
    btc = [r for r in returns("BTC-USD.CC") if r[1] == 1]
    by_day_btc = [np.std([r for d, g, r in btc if d.weekday() == k], ddof=1) for k in range(7)]
    btc_week = np.array([r for d, g, r in btc if d.weekday() < 5])
    btc_end = np.array([r for d, g, r in btc if d.weekday() >= 5])
    res = {"spx_n_one": len(one), "spx_n_mon": len(wkd), "spx_sd_one": one.std(ddof=1), "spx_sd_mon": wkd.std(ddof=1),
           "spx_var_ratio": wkd.var(ddof=1) / one.var(ddof=1), "spx_sd_ratio": wkd.std(ddof=1) / one.std(ddof=1),
           "btc_sd_week": btc_week.std(ddof=1), "btc_sd_end": btc_end.std(ddof=1),
           "btc_sd_ratio": btc_end.std(ddof=1) / btc_week.std(ddof=1), "btc_n": len(btc)}
    with (OUTPUT / "SFEweekendVol.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["series", "weekday_of_return", "sd_daily_log_return_pct"])
        writer.writerows([["SP500", DAYS[k], round(100 * s, 4)] for k, s in enumerate(by_day_spx)])
        writer.writerows([["BTC-USD.CC", DAYS[k], round(100 * s, 4)] for k, s in enumerate(by_day_btc)])
    fig, (a, b) = plt.subplots(1, 2, figsize=(5.5, 2.95), layout="constrained", width_ratios=(5, 7))
    for ax in (a, b):
        ax.spines[["top", "right"]].set_visible(False)
    a.bar(DAYS[:5], 100 * np.array(by_day_spx), color=["#BA007C"] + ["#0057D9"] * 4)
    ref = 100 * sqrt(3) * one.std(ddof=1)
    a.axhline(ref, color="#E84A00", ls="--", lw=1)
    a.text(4.4, ref, r"$\sqrt{3}\times$ one-day sd", color="#E84A00", ha="right", va="bottom", fontsize=7.5)
    a.set(title="S&P 500, 2017–2026", ylabel="Sd of daily log return (%)", ylim=(0, 2.2))
    b.bar(DAYS, 100 * np.array(by_day_btc), color=["#0057D9"] * 5 + ["#1A9E5C"] * 2)
    b.set(title="Bitcoin, 2019–2026")
    a.text(0, 100 * by_day_spx[0], "Fri→Mon", ha="center", va="bottom", fontsize=7.5)
    fig.savefig(OUTPUT / "SFEweekendVol.pdf", transparent=True, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(OUTPUT / "SFEweekendVol.png", dpi=180, transparent=True)
    plt.close(fig)
    return res


if __name__ == "__main__":
    print(main())
