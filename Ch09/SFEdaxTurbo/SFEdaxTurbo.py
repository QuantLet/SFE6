"""Knock-out (turbo) certificates on the DAX, 27 August to 25 November 2026 (Figure 9.1, Table 9.4).

Turbo long = down-and-out call, turbo short = up-and-out put, each with the barrier equal to the strike and a
ratio of 0.01 (one certificate is 1% of the option on one DAX point, valued at 1 EUR per point). Barriers are
5% and 10% below and above the close of 27 August 2026, rounded to 100 points. The DAX is a performance index,
so b = r; sigma is computed from the 60 daily log returns before 27 August 2026 and r is the one-year ECB AAA
spot rate. Values use the closed form of Section 9.3 with alpha = 2r/sigma^2 - 1:
    V = C(S) - (B/S)^alpha C(B^2/S),  and for the up-and-out put  V = P(S) - (B/S)^alpha P(B^2/S).
A Monte Carlo check with exact Brownian-bridge crossing probabilities (seed 2026) confirms both formulas.
Along the observed path a certificate is knocked out at the first close at or beyond its barrier
(only closing prices are available; intraday prices could knock it out earlier).

Author: Daniel Traian Pele
"""
import csv
import datetime as dt
import statistics
from math import erf, exp, log, sqrt
from pathlib import Path

import numpy as np

OUTPUT = Path(__file__).resolve().parent
SEED = 2026

START, END = "2026-08-27", "2026-11-25"


def history(series):
    with (OUTPUT / "observations.csv").open() as data:
        return {row["date"]: float(row["value"]) for row in csv.DictReader(data) if row["series"] == series}


def Phi(x):
    return .5 * (1 + erf(x / sqrt(2)))


def black_scholes(S, K, tau, sigma, r, put=False):
    """European call or put without dividends (b = r)."""
    if tau <= 0:
        return max(K - S, 0.) if put else max(S - K, 0.)
    d1 = (log(S / K) + (r + sigma ** 2 / 2) * tau) / (sigma * sqrt(tau))
    d2 = d1 - sigma * sqrt(tau)
    call = S * Phi(d1) - K * exp(-r * tau) * Phi(d2)
    return call - S + K * exp(-r * tau) if put else call


def volatility(prices, periods=252):
    """Annualised standard deviation of the 60 daily log returns before START."""
    pre = [prices[d] for d in sorted(prices) if d <= START][-61:]
    if len(pre) != 61:
        raise ValueError("A full window of 60 daily log returns is required.")
    return statistics.stdev(log(b / a) for a, b in zip(pre, pre[1:])) * sqrt(periods)


def year_fraction(a, b):
    return (dt.date.fromisoformat(b) - dt.date.fromisoformat(a)).days / 365


def dax_inputs():
    """DAX (performance index, dividends reinvested, so b = r) and the euro rate on 27 August 2026."""
    dax = history("GDAXI.INDX")
    return dax, volatility(dax), history("ECB.AAA.SR_1Y")[START] / 100, year_fraction(START, END)


def style(plt):
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})


def save(fig, name):
    fig.savefig(OUTPUT / f"{name}.pdf", transparent=True, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(OUTPUT / f"{name}.png", dpi=180, transparent=True)


def knock_out(S, K, B, tau, sigma, r, put=False):
    if (not put and S <= B) or (put and S >= B):
        return 0.
    if tau <= 0:
        return max(K - S, 0.) if put else max(S - K, 0.)
    alpha = 2 * r / sigma ** 2 - 1
    return black_scholes(S, K, tau, sigma, r, put) - (B / S) ** alpha * black_scholes(B * B / S, K, tau, sigma, r, put)


def monte_carlo(S, K, B, tau, sigma, r, put, paths=200_000, steps=90):
    rng = np.random.default_rng(SEED)
    dt_ = tau / steps
    x, alive, b = np.zeros(paths), np.ones(paths, bool), log(B / S)
    for _ in range(steps):
        x1 = x + (r - sigma ** 2 / 2) * dt_ + sigma * sqrt(dt_) * rng.standard_normal(paths)
        gap0, gap1 = (b - x, b - x1) if put else (x - b, x1 - b)
        cross = np.exp(-2 * np.maximum(gap0, 0) * np.maximum(gap1, 0) / (sigma ** 2 * dt_))
        alive &= (gap1 > 0) & (rng.random(paths) > cross)
        x = x1
    ST = S * np.exp(x)
    pay = np.where(alive, np.maximum(K - ST, 0) if put else np.maximum(ST - K, 0), 0) * exp(-r * tau)
    return pay.mean(), pay.std() / sqrt(paths)


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    style(plt)

    dax, sigma, r, tau = dax_inputs()
    S0 = dax[START]
    turbos = [("Long 5%", False, 100 * round(.95 * S0 / 100)), ("Long 10%", False, 100 * round(.90 * S0 / 100)),
              ("Short 5%", True, 100 * round(1.05 * S0 / 100)), ("Short 10%", True, 100 * round(1.10 * S0 / 100))]
    days = [d for d in sorted(dax) if START <= d <= END]
    rows, summary = [], []
    for name, put, B in turbos:
        price = .01 * knock_out(S0, B, B, tau, sigma, r, put)
        mc, se = monte_carlo(S0, B, B, tau, sigma, r, put)
        vanilla = .01 * black_scholes(S0, B, tau, sigma, r, put)
        out_day, path = None, []
        for d in days:
            S = dax[d]
            hit = S >= B if put else S <= B
            if out_day is None and hit:
                out_day = d
            path.append(0. if out_day else .01 * knock_out(S, B, B, year_fraction(d, END), sigma, r, put))
        payoff = 0. if out_day else .01 * (max(B - dax[END], 0.) if put else max(dax[END] - B, 0.))
        summary.append({"name": name, "put": put, "B": B, "price": price, "mc": .01 * mc, "mc_se": .01 * se,
                        "vanilla": vanilla, "knock_out": out_day, "payoff": payoff})
        rows.append(path)
    with (OUTPUT / "SFEdaxTurbo.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["certificate", "barrier_strike", "price_27Aug_EUR", "monte_carlo_EUR", "mc_std_error",
                         "plain_vanilla_EUR", "knocked_out_on", "payoff_25Nov_EUR"])
        for s in summary:
            writer.writerow([s["name"], s["B"], round(s["price"], 4), round(s["mc"], 4), round(s["mc_se"], 4),
                             round(s["vanilla"], 4), s["knock_out"] or "", round(s["payoff"], 4)])

    x = [dt.date.fromisoformat(d) for d in days]
    colors = ["#0057D9", "#6FA8FF", "#E84A00", "#FFA36B"]
    fig, (top, bot) = plt.subplots(2, 1, figsize=(5.5, 4.2), layout="constrained", sharex=True)
    for ax in (top, bot):
        ax.spines[["top", "right"]].set_visible(False)
    top.plot(x, [dax[d] for d in days], color="#BA007C", lw=1.1, label="DAX close (observed)")
    for s, c in zip(summary, colors):
        top.axhline(s["B"], color=c, lw=.9, ls="--")
        top.text(x[-1], s["B"], f" {s['B']:,.0f}".replace(",", "\u2009"), va="center", fontsize=7, color=c)
    top.set_ylabel("Index points")
    for s, path, c in zip(summary, rows, colors):
        bot.plot(x, path, color=c, lw=1.1, label=f"Turbo {s['name'].lower()} (barrier {s['B']:,.0f})".replace(",", "\u2009"))
    bot.set_ylabel("EUR")
    bot.xaxis.set_major_locator(mdates.MonthLocator())
    bot.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    bot.set_xlim(x[0], x[-1])
    fig.legend(loc="outside lower center", ncols=2, frameon=False, fontsize=7.5)
    save(fig, "SFEdaxTurbo")
    plt.close(fig)
    return {"S0": S0, "S_end": dax[END], "sigma": sigma, "r": r, "tau": tau, "turbos": summary}


if __name__ == "__main__":
    out = main()
    for k, v in out.items():
        if k != "turbos":
            print(k, v)
    for s in out["turbos"]:
        print(s)
