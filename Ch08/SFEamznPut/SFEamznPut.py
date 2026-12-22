"""The American put on Amazon along the observed path, 27 August to 25 November 2026 (Figure 8.5).

Strike K = 255 USD, volatility and rate as in SFEamerPut (fixed at their values of 27 August 2026), no
dividend. For each trading day the critical price S**(t) is computed for the remaining time to maturity
(trinomial tree a.) of Section 8.2 and bisection), together with the American and the European put at the
observed close. The holder exercises early as soon as the close falls to or below S**(t).

Author: Daniel Traian Pele
"""
import csv
import datetime as dt
import statistics
from math import erf, exp, log, sqrt
from pathlib import Path

import numpy as np

OUTPUT = Path(__file__).resolve().parent
START, END, STRIKE = "2026-08-27", "2026-11-25", 255.


def history(series):
    with (OUTPUT / "observations.csv").open() as data:
        return {row["date"]: float(row["value"]) for row in csv.DictReader(data) if row["series"] == series}

def trinomial(S, K, tau, sigma, r, b=None, n=500, put=False, american=False):
    """Trinomial model a.) of Section 8.2: u1 = u^2, u2 = 1, u3 = 1/u^2, p1 = p^2, p2 = 2p(1-p), p3 = (1-p)^2,
    with the binomial parameters u = exp(sigma sqrt(dt/2)) and p = 1/2 + (b - sigma^2/2) sqrt(dt/2) / (2 sigma).
    For American options the value at each node is the maximum of the discounted expectation and the
    intrinsic value."""
    b = r if b is None else b
    dt_ = tau / n
    u = exp(sigma * sqrt(dt_ / 2))
    p = .5 + .5 * (b - sigma ** 2 / 2) * sqrt(dt_ / 2) / sigma
    p1, p2, p3 = p * p, 2 * p * (1 - p), (1 - p) ** 2
    disc = exp(-r * dt_)

    def payoff(s):
        return np.maximum(K - s, 0.) if put else np.maximum(s - K, 0.)

    V = payoff(S * u ** (2 * np.arange(-n, n + 1)))
    for j in range(n - 1, -1, -1):
        V = disc * (p1 * V[2:] + p2 * V[1:-1] + p3 * V[:-2])
        if american:
            V = np.maximum(V, payoff(S * u ** (2 * np.arange(-j, j + 1))))
    return float(V[0])


def critical_price(K, tau, sigma, r, b=None, put=False, n=500, tol=1e-6):
    """Critical price S** (put) or S* (call) for the time to maturity tau: the boundary between the share
    prices where the American option equals its intrinsic value and those where it is worth more (bisection)."""
    lo, hi = (1e-6 * K, K) if put else (K, 20 * K)
    while hi - lo > tol * K:
        mid = (lo + hi) / 2
        intrinsic = K - mid if put else mid - K
        exercised = trinomial(mid, K, tau, sigma, r, b, n, put, True) - intrinsic < 1e-9 * K
        if exercised == put:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def Phi(x):
    return .5 * (1 + erf(x / sqrt(2)))


def black_scholes(S, K, tau, sigma, r, b=None, put=False):
    b = r if b is None else b
    y = (log(S / K) + (b - sigma ** 2 / 2) * tau) / (sigma * sqrt(tau))
    call = S * exp((b - r) * tau) * Phi(y + sigma * sqrt(tau)) - K * exp(-r * tau) * Phi(y)
    return call - S * exp((b - r) * tau) + K * exp(-r * tau) if put else call


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})

    amzn = history("AMZN.US")
    pre = [amzn[d] for d in sorted(amzn) if d <= START][-61:]
    if len(pre) != 61:
        raise ValueError("A full window of 60 daily log returns is required.")
    sigma = statistics.stdev(log(b / a) for a, b in zip(pre, pre[1:])) * sqrt(252)
    r = history("SVENY01")[START] / 100
    K, end = STRIKE, dt.date.fromisoformat(END)
    days = [d for d in sorted(amzn) if START <= d < END]
    tau0 = (end - dt.date.fromisoformat(START)).days / 365
    rows = []
    for d in days:
        tau = (end - dt.date.fromisoformat(d)).days / 365
        n = max(60, int(round(500 * tau / tau0)))
        S = amzn[d]
        rows.append([d, S, critical_price(K, tau, sigma, r, put=True, n=n),
                     trinomial(S, K, tau, sigma, r, n=n, put=True, american=True),
                     black_scholes(S, K, tau, sigma, r, put=True), max(K - S, 0.)])
    with (OUTPUT / "SFEamznPut.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["date", "AMZN_close_USD", "critical_price_USD", "american_put_USD", "european_put_USD",
                         "intrinsic_value_USD"])
        writer.writerows([[row[0]] + [round(v, 4) for v in row[1:]] for row in rows])

    gap = [row[1] - row[2] for row in rows]
    closest = int(np.argmin(gap))
    exercised = [row[0] for row in rows if row[1] <= row[2]]

    x = [dt.date.fromisoformat(row[0]) for row in rows] + [end]
    fig, (top, bot) = plt.subplots(2, 1, figsize=(5.5, 3.9), layout="constrained", sharex=True)
    for ax in (top, bot):
        ax.spines[["top", "right"]].set_visible(False)
    top.plot(x, [row[1] for row in rows] + [amzn[END]], color="#BA007C", lw=1.1, label="Amazon close $S_t$ (observed)")
    top.plot(x, [row[2] for row in rows] + [K], color="#0057D9", lw=1.2, label=r"Critical price $S^{**}(t)$")
    top.axhline(K, color="black", lw=.8, ls="-.", label=f"Strike $K={K:.0f}$")
    top.set_ylabel("USD")
    bot.plot(x[:-1], [row[3] for row in rows], color="#0057D9", lw=1.1, label="American put")
    bot.plot(x[:-1], [row[4] for row in rows], color="#E84A00", lw=1, ls="--", label="European put")
    bot.plot(x[:-1], [row[5] for row in rows], color="black", lw=.8, label="Intrinsic value")
    bot.set_ylabel("USD")
    bot.xaxis.set_major_locator(mdates.MonthLocator())
    bot.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    bot.set_xlim(x[0], x[-1])
    fig.legend(loc="outside lower center", ncols=3, frameon=False, fontsize=7.5)
    fig.savefig(OUTPUT / "SFEamznPut.pdf", transparent=True, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(OUTPUT / "SFEamznPut.png", dpi=180, transparent=True)
    plt.close(fig)
    last = rows[-1]
    return {"sigma": sigma, "r": r, "crit_start": rows[0][2], "crit_last": last[2], "last_date": last[0],
            "closest_date": rows[closest][0], "closest_close": rows[closest][1], "closest_crit": rows[closest][2],
            "closest_gap": gap[closest], "exercised": exercised, "S_end": amzn[END], "payoff": max(K - amzn[END], 0.),
            "premium_max": max(row[3] - row[4] for row in rows)}


if __name__ == "__main__":
    for key, value in main().items():
        print(f"{key:>14}: {value}")
