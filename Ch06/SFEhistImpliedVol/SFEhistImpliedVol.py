"""Historical versus implied volatility of the S&P 500.

Historical volatility: annualised standard deviation of the last 21 daily log returns of the S&P 500
(FRED series SP500), with Delta t = 1/252. Implied volatility: the VIX index (FRED series VIXCLS),
the 30-day implied volatility computed from S&P 500 index options. Both from 30 December 2016 to
25 November 2026. The realised volatility over the following 21 trading days is compared with the VIX
to measure the variance risk premium.

Author: Daniel Traian Pele
"""
import csv
import datetime as dt
from math import sqrt
from pathlib import Path

import numpy as np

OUTPUT = Path(__file__).resolve().parent
WINDOW = 21


def history(series):
    with (OUTPUT / "observations.csv").open() as data:
        return {r["date"]: float(r["value"]) for r in csv.DictReader(data)
                if r["series"] == series and r["value"] not in ("", ".")}


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    spx, vix = history("SP500"), history("VIXCLS")
    days = sorted(spx)
    r = np.diff(np.log([spx[d] for d in days]))
    rows = []
    for i in range(WINDOW, len(days)):
        d = days[i]
        hv = 100 * r[i - WINDOW:i].std(ddof=1) * sqrt(252)            # returns up to and including day d
        fwd = 100 * r[i:i + WINDOW].std(ddof=1) * sqrt(252) if i + WINDOW <= len(r) else np.nan
        if d in vix:
            rows.append((d, hv, vix[d], fwd))
    with (OUTPUT / "SFEhistImpliedVol.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["date", "historical_vol_21d_pct", "VIX_pct", "next_21d_realised_vol_pct"])
        writer.writerows([[d, round(h, 3), v, "" if np.isnan(f) else round(f, 3)] for d, h, v, f in rows])
    hv = np.array([x[1] for x in rows]); iv = np.array([x[2] for x in rows]); fw = np.array([x[3] for x in rows])
    ok = ~np.isnan(fw)
    x = [dt.date.fromisoformat(x[0]) for x in rows]
    fig, ax = plt.subplots(figsize=(5.5, 2.95), layout="constrained")
    ax.spines[["top", "right"]].set_visible(False)
    ax.plot(x, iv, color="#BA007C", lw=.8, label="Implied: VIX (observed)")
    ax.plot(x, hv, color="#0057D9", lw=.8, label="Historical: 21-day S&P 500 volatility")
    ax.set(ylabel="Annualised volatility (%)", xlim=(x[0], x[-1]), ylim=(0, None))
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    fig.legend(loc="outside lower center", ncols=2, frameon=False, fontsize=8)
    fig.savefig(OUTPUT / "SFEhistImpliedVol.pdf", transparent=True, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(OUTPUT / "SFEhistImpliedVol.png", dpi=180, transparent=True)
    plt.close(fig)
    last = rows[-1]
    return {"n": len(rows), "first": rows[0][0], "last": last[0], "mean_iv": iv.mean(), "mean_hv": hv.mean(),
            "share_iv_above_fwd": (iv[ok] > fw[ok]).mean(), "mean_premium": (iv[ok] - fw[ok]).mean(),
            "corr_iv_fwd": np.corrcoef(iv[ok], fw[ok])[0, 1], "corr_hv_fwd": np.corrcoef(hv[ok], fw[ok])[0, 1],
            "last_iv": last[2], "last_hv": last[1], "n_fwd": int(ok.sum()),
            "hv_max": hv.max(), "hv_max_date": rows[int(hv.argmax())][0], "iv_max": iv.max(), "iv_max_date": rows[int(iv.argmax())][0]}


if __name__ == "__main__":
    print(main())
