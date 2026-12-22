"""Black-Scholes value of the call sold by the bank in the hedging example.

The bank sells a European call on 100 000 shares of a non-dividend-paying stock: S = 98 EUR, K = 100 EUR,
20 weeks to maturity, r = 0.05 and sigma = 0.20.

Author: Daniel Traian Pele
"""
import csv
from math import erf, exp, log, sqrt
from pathlib import Path

OUTPUT = Path(__file__).resolve().parent
S, K, R, SIGMA, SHARES = 98., 100., .05, .2, 100_000
TAU = 20 / 52


def Phi(x):
    return .5 * (1 + erf(x / sqrt(2)))


def main():
    y = (log(S / K) + (R - SIGMA ** 2 / 2) * TAU) / (SIGMA * sqrt(TAU))
    per_share = S * Phi(y + SIGMA * sqrt(TAU)) - exp(-R * TAU) * K * Phi(y)
    res = {"tau": TAU, "per_share": per_share, "total": SHARES * per_share, "delta": Phi(y + SIGMA * sqrt(TAU)),
           "pv_strike": SHARES * K * exp(-R * TAU)}
    with (OUTPUT / "SFEBSCopt2.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["quantity", "value"])
        writer.writerows([[k, round(v, 6)] for k, v in res.items()])
    return res


if __name__ == "__main__":
    print(main())
