"""Implied volatility smiles of bitcoin options on Deribit.

Snapshot of all BTC options listed on Deribit, taken through the public API on 12 December 2026 at
14:07 UTC (mark implied volatilities). For each expiry we keep the out-of-the-money options (puts with
K < F, calls with K >= F), where F is the futures price of that expiry reported by Deribit, and plot
the implied volatility against the log-moneyness log(K/F).

Author: Daniel Traian Pele
"""
import csv
import datetime as dt
from math import log
from pathlib import Path

import numpy as np

OUTPUT = Path(__file__).resolve().parent
COLORS = ("#0057D9", "#E84A00", "#1A9E5C", "#6B3FA0", "#7A7A7A")


def expiry(code):
    return dt.datetime.strptime(code, "%d%b%y").replace(hour=8)          # Deribit expiries are at 08:00 UTC


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    with (OUTPUT / "observations.csv").open() as data:
        book = list(csv.DictReader(data))
    stamp = dt.datetime.strptime(book[0]["snapshot_utc"], "%Y-%m-%d %H:%M")
    rows = []
    for b in book:
        _, code, strike, kind = b["instrument"].split("-")
        F, K, iv = float(b["underlying_price"]), float(strike), float(b["mark_iv"])
        if (kind == "P" and K < F) or (kind == "C" and K >= F):
            tau = (expiry(code) - stamp).total_seconds() / (365 * 86400)
            rows.append((code, tau, K, F, log(K / F), iv))
    rows.sort(key=lambda r: (r[1], r[2]))
    with (OUTPUT / "SFEVolSurfPlot.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["expiry", "tau_years", "strike_USD", "futures_USD", "log_moneyness", "implied_vol_pct"])
        writer.writerows([[c, round(t, 5), k, f, round(m, 5), v] for c, t, k, f, m, v in rows])
    show = [c for c in ("18DEC26", "29JAN27", "26MAR27", "25JUN27", "24SEP27") if any(r[0] == c for r in rows)]
    fig, ax = plt.subplots(figsize=(5.5, 2.95), layout="constrained")
    ax.spines[["top", "right"]].set_visible(False)
    atm = {}
    for code, color in zip(show, COLORS):
        sel = [r for r in rows if r[0] == code and -0.7 <= r[4] <= 0.7]
        m, v = np.array([r[4] for r in sel]), np.array([r[5] for r in sel])
        ax.plot(m, v, "o-", ms=2.5, lw=1, color=color,
                label=f"{expiry(code):%d %b %Y} ($\\tau$={sel[0][1]:.2f})")
        atm[code] = float(np.interp(0, m, v))
    ax.axvline(0, color="0.6", lw=.7)
    ax.set(xlabel=r"Log-moneyness $\log(K/F)$", ylabel="Implied volatility (%)", xlim=(-.7, .7))
    fig.legend(loc="outside lower center", ncols=3, frameon=False, fontsize=7.5)
    fig.savefig(OUTPUT / "SFEVolSurfPlot.pdf", transparent=True, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(OUTPUT / "SFEVolSurfPlot.png", dpi=180, transparent=True)
    plt.close(fig)
    near = [r for r in rows if r[0] == show[0]]
    wing = lambda code, x: float(np.interp(x, [r[4] for r in rows if r[0] == code], [r[5] for r in rows if r[0] == code]))
    return {"stamp": stamp, "n": len(rows), "n_all": len(book), "atm": atm, "spot_fut": near[0][3],
            "put_wing_near": wing(show[0], -.2), "call_wing_near": wing(show[0], .2),
            "put_wing_far": wing(show[-1], -.3), "call_wing_far": wing(show[-1], .3), "show": show}


if __name__ == "__main__":
    print(main())
