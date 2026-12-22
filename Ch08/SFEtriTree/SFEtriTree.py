"""Trinomial trees for the textbook call and put of Section 8.2 (Tables 8.3 and 8.4).

The parameters are those of Table 7.1: S0 = 230, K = 210, tau = 0.5, sigma = 0.25, r = 0.04545, no dividend.
Approach a.) with n = 50 steps reproduces the 100-step binomial price of Table 7.2, and the American and
European put of Table 8.4. Approach b.) (the explicit difference scheme) is run with p = 1/3, i.e.
h = sqrt(3 dt / T), which satisfies the stability condition (8.12).

Author: Daniel Traian Pele
"""
import csv
from math import erf, exp, log, sqrt
from pathlib import Path

import numpy as np

OUTPUT = Path(__file__).resolve().parent
BOOK = dict(S=230., K=210., tau=.5, sigma=.25, r=.04545)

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


def binomial_call(S, K, tau, sigma, r, n):
    """European call in the binomial model of Chapter 7 with p = 1/2 + (r - sigma^2/2) sqrt(dt) / (2 sigma)."""
    dt_ = tau / n
    u = exp(sigma * sqrt(dt_))
    p = .5 + .5 * (r - sigma ** 2 / 2) * sqrt(dt_) / sigma
    V = np.maximum(S * u ** (2 * np.arange(n + 1) - n) - K, 0.)
    for _ in range(n):
        V = exp(-r * dt_) * (p * V[1:] + (1 - p) * V[:-1])
    return float(V[0])


def explicit_scheme(S, K, tau, sigma, r, n, prob=1 / 3):
    """Approach b.): u2 = exp((r - sigma^2/2) dt), u1,3 = u2 exp(+-sigma h sqrt(T/2)), p1 = p3 = dt/(T h^2)."""
    dt_ = tau / n
    h = sqrt(dt_ / (tau * prob))
    jump = sigma * h * sqrt(tau / 2)
    k = np.arange(-n, n + 1)
    V = np.maximum(S * np.exp(n * (r - sigma ** 2 / 2) * dt_ + k * jump) - K, 0.)
    for _ in range(n):
        V = exp(-r * dt_) * (prob * V[2:] + (1 - 2 * prob) * V[1:-1] + prob * V[:-2])
    return float(V[0]), h


def main():
    out = {
        "call_eur": trinomial(**BOOK, n=50),
        "call_am": trinomial(**BOOK, n=50, american=True),
        "put_eur": trinomial(**BOOK, n=50, put=True),
        "put_am": trinomial(**BOOK, n=50, put=True, american=True),
        "binomial_100": binomial_call(**BOOK, n=100),
        "bs_call": black_scholes(**BOOK),
        "bs_put": black_scholes(**BOOK, put=True),
    }
    out["explicit_50"], out["explicit_h"] = explicit_scheme(**BOOK, n=50)
    out["explicit_500"], _ = explicit_scheme(**BOOK, n=500)
    with (OUTPUT / "SFEtriTree.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["quantity", "value"])
        writer.writerows([[k, round(v, 6)] for k, v in out.items()])
    return out


if __name__ == "__main__":
    for key, value in main().items():
        print(f"{key:>14}: {value:.5f}")
