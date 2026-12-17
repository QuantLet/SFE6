"""A European call on Pfizer with a discrete dividend inside its life, 27 August to 25 November 2026.

Pfizer went ex-dividend on 6 November 2026 with a cash dividend of 0.43 USD per share. The call has strike
28 USD (the 27 August close rounded to one dollar). The volatility is the annualised standard deviation of
the 60 daily log returns before 27 August 2026, computed from dividend-adjusted closes, and the rate is the
one-year Treasury zero yield SVENY01 on 27 August 2026. The call is priced with 500-step binomial trees
(i) ignoring the dividend, (ii) with the dividend as a fixed amount of money, i.e. a tree for the random
component S~_t = S_t - D_t, and (iii) with the dividend as a percentage of the stock price; the figure shows
the observed (unadjusted) closes, the random component S~_t and the value of the call along the path.

Author: Daniel Traian Pele
"""
import csv
import datetime as dt
import statistics
from math import erf, exp, log, sqrt
from pathlib import Path

import numpy as np

OUTPUT = Path(__file__).resolve().parent
START, END = "2026-08-27", "2026-11-25"
EX_DATE, DIVIDEND = "2026-11-06", .43
STEPS = 500


def history(series):
    with (OUTPUT / "observations.csv").open() as data:
        return {row["date"]: float(row["value"]) for row in csv.DictReader(data) if row["series"] == series}


def Phi(x):
    return .5 * (1 + erf(x / sqrt(2)))


def black_scholes_call(S, K, tau, sigma, r):
    if tau <= 0:
        return max(S - K, 0.)
    y = (log(S / K) + (r - sigma ** 2 / 2) * tau) / (sigma * sqrt(tau))
    return S * Phi(y + sigma * sqrt(tau)) - exp(-r * tau) * K * Phi(y)


def binomial_call(S, K, tau, sigma, r, n=STEPS, factor_from=None, delta=0.):
    """CRR call (7.3)-(7.5); from step factor_from on all prices are multiplied by (1 - delta)."""
    if tau <= 0:
        return max(S - K, 0.)
    dt_ = tau / n
    u = exp(sigma * sqrt(dt_))
    p = .5 + .5 * (r - sigma ** 2 / 2) * sqrt(dt_) / sigma
    scale = 1 - delta if factor_from is not None and factor_from <= n else 1.
    V = np.maximum(scale * S * u ** (2 * np.arange(n + 1) - n) - K, 0.)
    for _ in range(n):
        V = exp(-r * dt_) * (p * V[1:] + (1 - p) * V[:-1])
    return float(V[0])


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})

    close, adjusted = history("PFE.US.close"), history("PFE.US.adjusted")
    rate = history("SVENY01")[START] / 100
    pre = [adjusted[d] for d in sorted(adjusted) if d <= START][-61:]
    if len(pre) != 61:
        raise ValueError("A full window of 60 daily log returns is required.")
    sigma = statistics.stdev(log(b / a) for a, b in zip(pre, pre[1:])) * sqrt(252)
    start, end, ex = (dt.date.fromisoformat(d) for d in (START, END, EX_DATE))
    tau = (end - start).days / 365
    t_star = (ex - start).days / 365
    S0, K = close[START], float(round(close[START]))

    pv = DIVIDEND * exp(-rate * t_star)
    no_div = binomial_call(S0, K, tau, sigma, rate)
    fixed = binomial_call(S0 - pv, K, tau, sigma, rate)
    # Percentage dividend: delta is the dividend relative to the forward price of the share at t*.
    delta = DIVIDEND / (S0 * exp(rate * t_star))
    i = int(np.ceil(t_star / (tau / STEPS)))
    pct = binomial_call(S0, K, tau, sigma, rate, factor_from=i, delta=delta)
    bs_fixed = black_scholes_call(S0 - pv, K, tau, sigma, rate)

    days = [d for d in sorted(close) if START <= d <= END]
    rows = []
    for d in days:
        t = (dt.date.fromisoformat(d) - start).days / 365
        D_t = DIVIDEND * exp(-rate * (t_star - t)) if d < EX_DATE else 0.
        remaining = tau - t
        n = max(1, int(round(STEPS * remaining / tau)))
        rows.append([d, close[d], close[d] - D_t, D_t,
                     binomial_call(close[d] - D_t, K, remaining, sigma, rate, n),
                     binomial_call(close[d], K, remaining, sigma, rate, n)])
    with (OUTPUT / "SFEdivPfizer.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["date", "PFE_close_USD", "random_component_USD", "PV_dividend_USD",
                         "call_fixed_dividend_USD", "call_ignoring_dividend_USD"])
        writer.writerows([[r[0]] + [round(v, 4) for v in r[1:]] for r in rows])

    x = [dt.date.fromisoformat(r[0]) for r in rows]
    fig, (top, bot) = plt.subplots(2, 1, figsize=(5.5, 3.9), layout="constrained", sharex=True)
    for ax in (top, bot):
        ax.spines[["top", "right"]].set_visible(False)
        ax.axvline(ex, color="0.55", lw=.8, ls=":")
    top.plot(x, [r[1] for r in rows], color="#BA007C", lw=1.1, label="Pfizer close $S_t$ (observed)")
    top.plot(x, [r[2] for r in rows], color="#0057D9", lw=1, ls="--", label=r"Random component $\tilde S_t=S_t-D_t$")
    top.axhline(K, color="black", lw=.8, ls="-.", label=f"Strike $K={K:.0f}$")
    top.set_ylabel("USD")
    top.text(ex, top.get_ylim()[1], " ex-dividend 6 Nov 2026", fontsize=7.5, va="top", color="0.35")
    bot.plot(x, [r[4] for r in rows], color="#0057D9", lw=1.1, label="Call, fixed dividend tree")
    bot.plot(x, [r[5] for r in rows], color="#E84A00", lw=1, ls="--", label="Call, dividend ignored")
    bot.set_ylabel("USD")
    bot.xaxis.set_major_locator(mdates.MonthLocator())
    bot.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    bot.set_xlim(x[0], x[-1])
    fig.legend(loc="outside lower center", ncols=3, frameon=False, fontsize=7.5)
    fig.savefig(OUTPUT / "SFEdivPfizer.pdf", transparent=True, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(OUTPUT / "SFEdivPfizer.png", dpi=180, transparent=True)
    plt.close(fig)

    before = max(d for d in close if d < EX_DATE)
    return {"S0": S0, "K": K, "sigma": sigma, "rate": rate, "tau": tau, "t_star": t_star, "pv": pv,
            "no_div": no_div, "fixed": fixed, "pct": pct, "delta": delta, "bs_fixed": bs_fixed,
            "ST": close[END], "payoff": max(close[END] - K, 0.), "before_date": before, "close_before": close[before],
            "close_ex": close[EX_DATE], "drop": close[before] - close[EX_DATE],
            "gap_max": max(abs(r[5] - r[4]) for r in rows)}


if __name__ == "__main__":
    for key, value in main().items():
        print(key, value)
