"""American and European options on the euro, 27 August to 25 November 2026.

The call on the euro of Chapter 7 (Table 7.3): spot EUR/USD on 27 August 2026, strike rounded to the cent,
domestic rate r the one-year Treasury zero yield SVENY01, foreign rate d the one-year ECB AAA spot rate,
cost of carry b = r - d, volatility from the 60 daily log returns before 27 August 2026 (Monday to Friday
closes). The trinomial tree a.) of Section 8.2 (500 steps) prices the European and American call and put;
the script checks the bounds of Theorem 8.2 for continuous costs of carry with b < r. Along the observed
path it computes, for each trading day, the critical price S**(t) of the American put for the remaining time
to maturity and records the first close at or below it, the day on which the put holder exercises early.

Author: Daniel Traian Pele
"""
import csv
import datetime as dt
import statistics
from math import erf, exp, log, sqrt
from pathlib import Path

import numpy as np

OUTPUT = Path(__file__).resolve().parent
START, END, STEPS = "2026-08-27", "2026-11-25", 500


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
    fx = {d: v for d, v in history("EURUSD.FOREX").items() if dt.date.fromisoformat(d).weekday() < 5}
    r, d = history("SVENY01")[START] / 100, history("ECB.AAA.SR_1Y")[START] / 100
    pre = [fx[x] for x in sorted(fx) if x <= START][-61:]
    if len(pre) != 61:
        raise ValueError("A full window of 60 daily log returns is required.")
    sigma = statistics.stdev(log(b / a) for a, b in zip(pre, pre[1:])) * sqrt(252)
    tau = (dt.date.fromisoformat(END) - dt.date.fromisoformat(START)).days / 365
    S0, K, b = fx[START], round(fx[START], 2), r - d
    out = {"S0": S0, "K": K, "sigma": sigma, "r": r, "d": d, "b": b, "tau": tau}
    for put in (False, True):
        name = "put" if put else "call"
        out[f"{name}_eur"] = trinomial(S0, K, tau, sigma, r, b, STEPS, put)
        out[f"{name}_am"] = trinomial(S0, K, tau, sigma, r, b, STEPS, put, True)
        out[f"{name}_bs"] = black_scholes(S0, K, tau, sigma, r, b, put)
    out["s_star"] = critical_price(K, tau, sigma, r, b)
    out["s_star2"] = critical_price(K, tau, sigma, r, b, put=True)
    out["upper"] = out["put_am"] + S0 - K * exp(-r * tau)
    out["lower"] = out["put_am"] + S0 * exp((b - r) * tau) - K
    end = dt.date.fromisoformat(END)
    path = []
    for day in [x for x in sorted(fx) if START <= x < END]:
        rest = (end - dt.date.fromisoformat(day)).days / 365
        n = max(60, int(round(STEPS * rest / tau)))
        path.append([day, fx[day], critical_price(K, rest, sigma, r, b, put=True, n=n),
                     trinomial(fx[day], K, rest, sigma, r, b, n, True, True),
                     trinomial(fx[day], K, rest, sigma, r, b, n, True)])
    with (OUTPUT / "SFEamerEuro.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["date", "EURUSD_close", "critical_price_put", "american_put", "european_put"])
        writer.writerows([[row[0]] + [round(v, 6) for v in row[1:]] for row in path])
    hit = next(row for row in path if row[1] <= row[2])
    out.update({"exercise_date": hit[0], "exercise_close": hit[1], "exercise_crit": hit[2],
                "exercise_value": K - hit[1], "exercise_eur_put": hit[4], "S_end": fx[END], "payoff_end": max(K - fx[END], 0.),
                "exercise_days_left": (end - dt.date.fromisoformat(hit[0])).days})
    return out


if __name__ == "__main__":
    for key, value in main().items():
        print(f"{key:>18}: {value}")
