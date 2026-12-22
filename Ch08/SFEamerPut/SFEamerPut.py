"""European and American put on Amazon, 27 August 2026 (Figure 8.1).

The put has the strike K = 255 USD and the maturity 25 November 2026 of the Amazon call of Chapter 1. The
volatility is the annualised standard deviation of the 60 daily log returns before 27 August 2026 and the
rate is the one-year Treasury zero yield SVENY01 on that day; Amazon pays no dividend, so b = r. The
American put is priced with the trinomial tree a.) of Section 8.2 (n = 500 steps), the European put with
the Black-Scholes formula. The figure shows both values against the share price, the intrinsic value K - S
and the lower bound K exp(-r tau) - S of the European put, and marks the critical price S**.

Author: Daniel Traian Pele
"""
import csv
import datetime as dt
import statistics
from math import erf, exp, log, sqrt
from pathlib import Path

import numpy as np

OUTPUT = Path(__file__).resolve().parent
START, END, STRIKE, STEPS = "2026-08-27", "2026-11-25", 255., 500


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


def inputs():
    amzn = history("AMZN.US")
    pre = [amzn[d] for d in sorted(amzn) if d <= START][-61:]
    if len(pre) != 61:
        raise ValueError("A full window of 60 daily log returns is required.")
    sigma = statistics.stdev(log(b / a) for a, b in zip(pre, pre[1:])) * sqrt(252)
    tau = (dt.date.fromisoformat(END) - dt.date.fromisoformat(START)).days / 365
    return amzn[START], sigma, history("SVENY01")[START] / 100, tau


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})

    S0, sigma, r, tau = inputs()
    K = STRIKE
    p_am = trinomial(S0, K, tau, sigma, r, n=STEPS, put=True, american=True)
    s_crit = critical_price(K, tau, sigma, r, put=True)
    p_eur = black_scholes(S0, K, tau, sigma, r, put=True)
    p_eur_tree = trinomial(S0, K, tau, sigma, r, n=STEPS, put=True)
    c_am = trinomial(S0, K, tau, sigma, r, n=STEPS, american=True)
    c_eur_tree = trinomial(S0, K, tau, sigma, r, n=STEPS)
    c_eur = black_scholes(S0, K, tau, sigma, r)

    grid = np.linspace(120, 330, 85)
    rows = [[s, black_scholes(s, K, tau, sigma, r, put=True),
             trinomial(s, K, tau, sigma, r, n=STEPS, put=True, american=True), max(K - s, 0.)] for s in grid]
    with (OUTPUT / "SFEamerPut.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["share_price_USD", "european_put_USD", "american_put_USD", "intrinsic_value_USD"])
        writer.writerows([[round(v, 4) for v in row] for row in rows])

    fig, (ax, low) = plt.subplots(2, 1, figsize=(5.5, 4.4), layout="constrained", sharex=True,
                                  gridspec_kw={"height_ratios": [3, 2]})
    x = [row[0] for row in rows]
    for a in (ax, low):
        a.spines[["top", "right"]].set_visible(False)
        a.axvline(s_crit, color="0.55", lw=.8, ls="-.")
    ax.plot(x, [row[2] for row in rows], color="#0057D9", lw=1.4, label=r"American put $P_{am}$")
    ax.plot(x, [row[1] for row in rows], color="#E84A00", lw=1.1, ls="--", label=r"European put $P_{eur}$")
    ax.plot(x, [row[3] for row in rows], color="black", lw=.8, label=r"Intrinsic value $\max(K-S,0)$")
    ax.plot(x, [max(K * exp(-r * tau) - s, 0) for s in x], color="0.5", lw=.8, ls=":",
            label=r"$\max(Ke^{-r\tau}-S,0)$")
    ax.plot([S0], [p_am], "o", color="#BA007C", ms=4.5, label=f"Amazon close, 27 Aug 2026 ({S0:.2f} USD)")
    ax.text(s_crit, ax.get_ylim()[1] * .97, f" $S^{{**}}={s_crit:.2f}$", fontsize=8, va="top", color="0.3")
    ax.set_ylabel("Put value (USD)")
    ax.set_ylim(0, None)
    low.axhline(0, color="black", lw=.8)
    low.plot(x, [row[2] - row[3] for row in rows], color="#0057D9", lw=1.4)
    low.plot(x, [row[1] - row[3] for row in rows], color="#E84A00", lw=1.1, ls="--")
    low.set_ylabel("Value minus\nintrinsic value")
    low.set_xlabel("Share price $S$ (USD)")
    low.set_xlim(x[0], x[-1])
    fig.legend(loc="outside lower center", ncols=2, frameon=False, fontsize=7.5)
    fig.savefig(OUTPUT / "SFEamerPut.pdf", transparent=True, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(OUTPUT / "SFEamerPut.png", dpi=180, transparent=True)
    plt.close(fig)
    return {"S0": S0, "K": K, "sigma": sigma, "r": r, "tau": tau, "p_am": p_am, "p_eur": p_eur,
            "p_eur_tree": p_eur_tree, "premium": p_am - p_eur_tree, "c_eur_tree": c_eur_tree, "s_crit": s_crit, "c_am": c_am, "c_eur": c_eur}


if __name__ == "__main__":
    for key, value in main().items():
        print(f"{key:>10}: {value:.5f}")
