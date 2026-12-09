"""Long at-the-money straddle on one bitcoin, same dates and rate as the Amazon straddle.

Author: Daniel Traian Pele
"""
import csv
import datetime as dt
import math
import statistics
from math import exp, log, sqrt
from pathlib import Path
from statistics import NormalDist

import numpy as np

OUTPUT = Path(__file__).resolve().parent


def history(series):
    with (OUTPUT / "observations.csv").open() as data:
        return {row["date"]: float(row["value"]) for row in csv.DictReader(data)
                if row["series"] == series}


def write_csv(name, header, values):
    with (OUTPUT / (name + ".csv")).open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(header)
        writer.writerows(values)


START, END = "2026-08-27", "2026-11-25"
DAYS = (dt.date.fromisoformat(END) - dt.date.fromisoformat(START)).days
T = DAYS / 365
BTC = history("BTC-USD.CC")
S0, ST = BTC[START], BTC[END]
RATE = history("SVENY01")[START] / 100
# Bitcoin trades every calendar day: 60 daily log returns, annualized with 365 days.
pretrade = [BTC[day] for day in sorted(BTC) if day <= START][-61:]
if len(pretrade) != 61:
    raise ValueError("A full window of 60 daily log returns is required.")
SIGMA = statistics.stdev(math.log(b / a) for a, b in zip(pretrade, pretrade[1:])) * math.sqrt(365)
K = 1000 * round(S0 / 1000)
GROWTH = math.exp(RATE * T)


def premium(kind):
    normal = NormalDist()
    total_vol = SIGMA * sqrt(T)
    d1 = (log(S0 / K) + (RATE + .5 * SIGMA**2) * T) / total_vol
    d2 = d1 - total_vol
    if kind == "call":
        return S0 * normal.cdf(d1) - K * exp(-RATE * T) * normal.cdf(d2)
    return K * exp(-RATE * T) * normal.cdf(-d2) - S0 * normal.cdf(-d1)


def save(fig, name):
    import matplotlib.pyplot as plt
    fig.savefig(OUTPUT / (name + ".pdf"), transparent=True, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(OUTPUT / (name + ".png"), dpi=180, transparent=True)
    plt.close(fig)


def main():
    call, put = premium("call"), premium("put")
    assert abs((call - put) - (S0 - K / GROWTH)) < 1e-8          # put-call parity
    debit = (call + put) * GROWTH
    lower, upper = K - debit, K + debit
    payoff = abs(ST - K)
    profit = payoff - debit
    grid = np.linspace(.6 * S0, 1.4 * S0, 401)
    write_csv("SFEbtcStraddle", ["terminal_BTC_USD", "payoff_USD", "profit_at_expiry_USD"],
              zip(grid, abs(grid - K), abs(grid - K) - debit))
    summary = {"spot_start": S0, "spot_end": ST, "strike": K, "sigma": SIGMA, "rate": RATE,
               "call": call, "put": put, "debit_at_expiry": debit, "lower": lower, "upper": upper,
               "move_pct": 100 * debit / K, "payoff": payoff, "profit": profit}
    write_csv("SFEbtcStraddle_summary", list(summary), [list(summary.values())])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "mathtext.fontset": "cm"})
    fig = plt.figure(figsize=(5.5, 3.29))
    ax = fig.add_axes((0.16, 0.25, 0.80, 0.71))
    ax.set(xlabel="Bitcoin price at expiry (USD thousands)", ylabel="USD thousands per BTC")
    ax.spines[["top", "right"]].set_visible(False)
    ax.axhline(0, color="0.6", linewidth=.7)
    ax.plot(grid / 1e3, abs(grid - K) / 1e3, color="#0057D9", label="Payoff")
    ax.plot(grid / 1e3, (abs(grid - K) - debit) / 1e3, "--", color="#E84A00", label="Profit at expiry")
    ax.axvline(K / 1e3, color="0.7", ls=":", lw=.7)
    ax.scatter([ST / 1e3], [payoff / 1e3], color="#BA007C", s=24, zorder=3, label="Observed close, 25 Nov 2026")
    ax.scatter([lower / 1e3, upper / 1e3], [0, 0], marker="o", facecolors="none", edgecolors="#E84A00", zorder=4)
    fig.legend(loc="lower center", bbox_to_anchor=(0.5, 0.0), ncols=3, frameon=False, fontsize=8)
    save(fig, "SFEbtcStraddle")
    return summary


if __name__ == "__main__":
    print(main())
