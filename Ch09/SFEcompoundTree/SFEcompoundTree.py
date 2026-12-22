"""Call on a call in the Cox-Ross-Rubinstein tree (Tables 9.1-9.3) and the closed form of Geske (1979).

Textbook example: S0 = 230, sigma = 0.25, one year in steps of dt = 0.2, call with K2 = 210 and T2 = 1, compound
option with K1 = 20 and T1 = 0.4. The tables of the fifth edition are reproduced with r = 0.04545 (the rate of
Table 7.1, not stated in the fifth edition) and the binomial parameters of Chapter 7,
u = exp(sigma sqrt(dt)), p = 1/2 + (r - sigma^2/2) sqrt(dt) / (2 sigma).
The tree is then refined (n steps per year) and compared with the Geske formula.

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

from scipy.stats import multivariate_normal

S0, SIGMA, R, K1, K2, T1, T2 = 230., .25, .04545, 20., 210., .4, 1.


def Phi(x):
    return .5 * (1 + erf(x / sqrt(2)))


def black_scholes(S, K, tau, sigma, r):
    d1 = (log(S / K) + (r + sigma ** 2 / 2) * tau) / (sigma * sqrt(tau))
    return S * Phi(d1) - K * exp(-r * tau) * Phi(d1 - sigma * sqrt(tau))


def compound_tree(n_per_year):
    dt_ = 1 / n_per_year
    n2, n1 = round(T2 / dt_), round(T1 / dt_)
    u = exp(SIGMA * sqrt(dt_))
    p = .5 + .5 * (R - SIGMA ** 2 / 2) * sqrt(dt_) / SIGMA

    def prices(j):
        return S0 * u ** (j - 2 * np.arange(j + 1))

    V = np.maximum(prices(n2) - K2, 0.)
    calls = {n2: V}
    for j in range(n2 - 1, -1, -1):
        V = exp(-R * dt_) * (p * V[:-1] + (1 - p) * V[1:])
        calls[j] = V
    W = np.maximum(calls[n1] - K1, 0.)
    compound = {n1: W}
    for j in range(n1 - 1, -1, -1):
        W = exp(-R * dt_) * (p * W[:-1] + (1 - p) * W[1:])
        compound[j] = W
    return {"prices": {j: prices(j) for j in range(n2 + 1)}, "calls": calls, "compound": compound, "u": u, "p": p}


def geske():
    """Geske (1979): call on a call, with the critical price S* where C(S*, T2 - T1) = K1."""
    lo, hi = 1e-6, 10 * K2
    while hi - lo > 1e-10:
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if black_scholes(mid, K2, T2 - T1, SIGMA, R) < K1 else (lo, mid)
    s_star = (lo + hi) / 2
    rho = sqrt(T1 / T2)
    a1 = (log(S0 / s_star) + (R + SIGMA ** 2 / 2) * T1) / (SIGMA * sqrt(T1))
    b1 = (log(S0 / K2) + (R + SIGMA ** 2 / 2) * T2) / (SIGMA * sqrt(T2))
    a2, b2 = a1 - SIGMA * sqrt(T1), b1 - SIGMA * sqrt(T2)
    M = lambda a, b: float(multivariate_normal(mean=[0, 0], cov=[[1, rho], [rho, 1]]).cdf([a, b]))
    value = S0 * M(a1, b1) - K2 * exp(-R * T2) * M(a2, b2) - K1 * exp(-R * T1) * Phi(a2)
    return value, s_star


def main():
    book = compound_tree(5)
    with (OUTPUT / "SFEcompoundTree.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["time", "node", "stock_price", "call_K2", "compound_option"])
        for j in range(6):
            for k, s in enumerate(book["prices"][j]):
                comp = book["compound"][j][k] if j <= 2 else ""
                writer.writerow([round(.2 * j, 1), k, round(s, 2), round(book["calls"][j][k], 2),
                                 comp if comp == "" else round(comp, 2)])
    fine = {n: compound_tree(n)["compound"][0][0] for n in (50, 250, 1000)}
    value, s_star = geske()
    return {"u": book["u"], "p": book["p"], "call0": book["calls"][0][0], "compound0": book["compound"][0][0],
            "compound_up": book["compound"][1][0], "compound_down": book["compound"][1][1],
            "calls_T1": book["calls"][2].tolist(), "tree50": fine[50], "tree250": fine[250], "tree1000": fine[1000],
            "geske": value, "s_star": s_star}


if __name__ == "__main__":
    for key, value in main().items():
        print(f"{key:>14}: {value}")
