"""Black-Scholes value of the Chapter 1 Amazon call along the observed share price path.

The call has strike 255 USD and runs from 27 August to 25 November 2026. The volatility is the
annualised standard deviation of the 60 daily log returns before 27 August 2026 and the rate is the
one-year Treasury zero yield (SVENY01) on 27 August 2026, as in Chapter 1.

Author: Daniel Traian Pele
"""
import csv
import datetime as dt
import statistics
from math import erf, exp, log, sqrt
from pathlib import Path

OUTPUT = Path(__file__).resolve().parent
START, END = "2026-08-27", "2026-11-25"


def history(series):
    with (OUTPUT / "observations.csv").open() as data:
        return {row["date"]: float(row["value"]) for row in csv.DictReader(data) if row["series"] == series}


def Phi(x):
    return .5 * (1 + erf(x / sqrt(2)))


def call(S, tau, K, r, sigma):
    if tau <= 0:
        return max(S - K, 0.)
    y = (log(S / K) + (r - sigma ** 2 / 2) * tau) / (sigma * sqrt(tau))
    return S * Phi(y + sigma * sqrt(tau)) - exp(-r * tau) * K * Phi(y)


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    amzn = history("AMZN.US")
    rate = history("SVENY01")[START] / 100
    pre = [amzn[d] for d in sorted(amzn) if d <= START][-61:]
    sigma = statistics.stdev(log(b / a) for a, b in zip(pre, pre[1:])) * sqrt(252)
    K = 5 * round(amzn[START] / 5)
    end = dt.date.fromisoformat(END)
    days = [d for d in sorted(amzn) if START <= d <= END]
    rows = []
    for d in days:
        tau = (end - dt.date.fromisoformat(d)).days / 365
        rows.append([d, amzn[d], tau, call(amzn[d], tau, K, rate, sigma), max(amzn[d] - K, 0.)])
    with (OUTPUT / "SFEbsbm.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["date", "AMZN_USD", "tau_years", "bs_call_USD", "intrinsic_USD"])
        writer.writerows([[r[0], r[1], round(r[2], 6), round(r[3], 4), round(r[4], 4)] for r in rows])
    x = [dt.date.fromisoformat(r[0]) for r in rows]
    fig, (top, bot) = plt.subplots(2, 1, figsize=(5.5, 3.9), layout="constrained", sharex=True)
    for ax in (top, bot):
        ax.spines[["top", "right"]].set_visible(False)
    top.plot(x, [r[1] for r in rows], color="#BA007C", lw=1.1, label="Amazon close $S_t$ (observed)")
    top.axhline(K, color="black", lw=.8, ls="--", label=f"Strike $K={K}$")
    top.set_ylabel("USD")
    bot.plot(x, [r[3] for r in rows], color="#0057D9", lw=1.1, label=r"Black–Scholes value $C(S_t,\tau)$")
    bot.plot(x, [r[4] for r in rows], color="#E84A00", lw=1, ls="--", label="Intrinsic value $\\max(S_t-K,0)$")
    bot.set_ylabel("USD")
    bot.xaxis.set_major_locator(mdates.MonthLocator())
    bot.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    bot.set_xlim(x[0], x[-1])
    fig.legend(loc="outside lower center", ncols=2, frameon=False, fontsize=8)
    fig.savefig(OUTPUT / "SFEbsbm.pdf", transparent=True, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(OUTPUT / "SFEbsbm.png", dpi=180, transparent=True)
    plt.close(fig)
    peak = max(rows, key=lambda r: r[3])
    low = min(rows, key=lambda r: r[3])
    return {"K": K, "sigma": sigma, "rate": rate, "C0": rows[0][3], "S0": rows[0][1], "ST": rows[-1][1],
            "peak": peak[3], "peak_date": peak[0], "peak_S": peak[1], "low": low[3], "low_date": low[0], "n": len(rows)}


if __name__ == "__main__":
    print(main())
