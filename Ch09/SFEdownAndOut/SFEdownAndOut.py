"""Down-and-out call: two simulated paths (Figure 9.2) and continuous versus daily monitoring.

Figure: two geometric Brownian motion paths (seed 2026, S0 = 100, sigma = 0.6, r = 0.05, one year,
barrier B = 25); after the first touch of the barrier the path is drawn in orange, as the option is dead.
Monitoring: the DAX turbo long with barrier and strike 25 000 of SFEdaxTurbo, 27 August to 25 November 2026.
The continuously monitored price is the closed form of Section 9.3. With daily monitoring (the 63 trading
days of the period, closing prices only) the option is knocked out less often and is worth more. Monte Carlo
(seed 2026) for daily monitoring is compared with the correction of Broadie, Glasserman and Kou (1997): the
closed form evaluated at the shifted barrier B exp(-0.5826 sigma sqrt(dt)).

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

BETA = 0.5826  # -zeta(1/2)/sqrt(2 pi)


def down_and_out(S, K, B, tau, sigma, r):
    alpha = 2 * r / sigma ** 2 - 1
    return black_scholes(S, K, tau, sigma, r) - (B / S) ** alpha * black_scholes(B * B / S, K, tau, sigma, r)


def daily_monte_carlo(S, K, B, times, sigma, r, paths=400_000):
    rng = np.random.default_rng(SEED)
    x, alive, t_prev = np.full(paths, log(S)), np.ones(paths, bool), 0.
    for t in times:
        h = t - t_prev
        x = x + (r - sigma ** 2 / 2) * h + sigma * sqrt(h) * rng.standard_normal(paths)
        alive &= x > log(B)
        t_prev = t
    pay = np.where(alive, np.maximum(np.exp(x) - K, 0), 0) * exp(-r * times[-1])
    return pay.mean(), pay.std() / sqrt(paths)


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    style(plt)

    rng = np.random.default_rng(SEED)
    n, S0, sig, rr, B = 1000, 100., .6, .05, 25.
    t = np.linspace(0, 1, n + 1)
    fig, ax = plt.subplots(figsize=(5.5, 3.3), layout="constrained")
    ax.spines[["top", "right"]].set_visible(False)
    found = 0
    for attempt in range(200):
        z = rng.standard_normal(n)
        path = S0 * np.exp(np.concatenate([[0], np.cumsum((rr - sig ** 2 / 2) / n + sig * sqrt(1 / n) * z)]))
        hit = np.flatnonzero(path <= B)
        if found == 0 and len(hit) and 300 < hit[0] < 800 and path[-1] > B:
            i = hit[0]
            ax.plot(t[:i + 1], path[:i + 1], color="#0057D9", lw=.8)
            ax.plot(t[i:], path[i:], color="#E84A00", lw=.8, label="Path after the knock-out")
            found = 1
        elif found == 1 and not len(hit) and path.max() < 300:
            ax.plot(t, path, color="#0057D9", lw=.8, label="Path that stays above the barrier")
            found = 2
            break
    ax.axhline(B, color="black", lw=.9, label=f"Barrier $B={B:.0f}$")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, None)
    ax.set_xlabel("Time $t$ (years)")
    ax.set_ylabel("Asset price")
    fig.legend(loc="outside lower center", ncols=3, frameon=False, fontsize=7.5)
    save(fig, "SFEdownAndOut")
    plt.close(fig)

    dax, sigma, r, tau = dax_inputs()
    S, K = dax[START], 25000.
    days = [d for d in sorted(dax) if START < d <= END]
    times = np.array([year_fraction(START, d) for d in days])
    dt_ = tau / len(days)
    cont = down_and_out(S, K, K, tau, sigma, r)
    mc, se = daily_monte_carlo(S, K, K, times, sigma, r)
    shifted = K * exp(-BETA * sigma * sqrt(dt_))
    bgk = black_scholes(S, K, tau, sigma, r) - (shifted / S) ** (2 * r / sigma ** 2 - 1) * black_scholes(shifted ** 2 / S, K, tau, sigma, r)
    out = {"continuous": .01 * cont, "daily_mc": .01 * mc, "daily_se": .01 * se, "bgk": .01 * bgk,
           "shifted_barrier": shifted, "monitoring_days": len(days), "vanilla": .01 * black_scholes(S, K, tau, sigma, r)}
    with (OUTPUT / "SFEdownAndOut.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["quantity", "value"])
        writer.writerows([[k, round(v, 6)] for k, v in out.items()])
    return out


if __name__ == "__main__":
    for k, v in main().items():
        print(f"{k:>16}: {v}")
