"""Monte Carlo study of the stop-loss and delta-hedging strategies for a written European call.

Setting of the hedging example: S_0 = 98, K = 100, r = 0.05, sigma = 0.20, 20 weeks to maturity and a
real-world drift mu = 0.13. For each of M simulated paths the cost of writing and hedging one call is the
present value of all hedge cash flows. The risk measure is L = (standard deviation of the cost) / (Black-Scholes
price); a perfect hedge has L = 0.

Author: Daniel Traian Pele
"""
import csv
from math import erf, exp, log, sqrt
from pathlib import Path

import numpy as np

OUTPUT = Path(__file__).resolve().parent
S0, K, R, SIGMA, MU, WEEKS = 98., 100., .05, .2, .13, 20
T = WEEKS / 52
M, SEED, FINE = 10_000, 2026, 4            # FINE steps per week
INTERVALS = (5, 4, 2, 1, .5, .25)          # weeks between rebalancing trades
Phi = np.vectorize(lambda x: .5 * (1 + erf(x / sqrt(2))))


def bs_call(S, tau):
    y = (log(S / K) + (R - SIGMA ** 2 / 2) * tau) / (SIGMA * sqrt(tau))
    return S * float(Phi(y + SIGMA * sqrt(tau))) - exp(-R * tau) * K * float(Phi(y))


def delta(S, tau):
    if tau <= 0:
        return (S > K).astype(float)
    y = (np.log(S / K) + (R - SIGMA ** 2 / 2) * tau) / (SIGMA * sqrt(tau))
    return Phi(y + SIGMA * sqrt(tau))


def paths():
    rng = np.random.default_rng(SEED)
    n, dt = WEEKS * FINE, T / (WEEKS * FINE)
    Z = rng.standard_normal((M, n))
    logS = np.log(S0) + np.cumsum((MU - SIGMA ** 2 / 2) * dt + SIGMA * sqrt(dt) * Z, axis=1)
    return np.column_stack([np.full(M, S0), np.exp(logS)])


def costs(S, weeks, strategy):
    step = int(round(weeks * FINE))
    idx = np.arange(0, S.shape[1], step)
    times = idx / FINE / 52
    held = np.zeros(S.shape[0])
    cost = np.zeros(S.shape[0])
    for j, t in zip(idx, times):
        s = S[:, j]
        target = (s > K).astype(float) if strategy == "stop-loss" else delta(s, T - t)
        cost += (target - held) * s * np.exp(-R * t)          # buy (or sell) shares, discounted to 0
        held = target
    # the last trade is at T, where the target is 1 share if S_T > K and 0 otherwise;
    # the share is then delivered to the option holder against K
    assert idx[-1] == S.shape[1] - 1
    cost -= (S[:, -1] > K) * K * np.exp(-R * T)
    return cost


def main():
    S = paths()
    price = bs_call(S0, T)
    rows = []
    for strategy in ("stop-loss", "delta"):
        for w in INTERVALS:
            c = costs(S, w, strategy)
            rows.append([strategy, w, c.mean(), c.std(), c.std() / price])
    with (OUTPUT / "SFEhedgeSim.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["strategy", "weeks_between_trades", "mean_cost", "sd_cost", "L"])
        writer.writerows([[a, b, round(c, 4), round(d, 4), round(e, 3)] for a, b, c, d, e in rows])
    return {"price": price, "rows": rows, "M": M}


if __name__ == "__main__":
    out = main()
    print(out["price"])
    for r in out["rows"]:
        print(r)
