"""Price of a European call with the Black-Scholes formula under four approximations of the normal cdf.

S = 230, K = 210, tau = 0.5, r = 0.04545, sigma = 0.25, no dividends. The four approximations are those
of SFENormalApprox, copied here so that the Quantlet runs on its own.

Author: Daniel Traian Pele
"""
import csv
from math import erf, exp, factorial, log, pi, sqrt
from pathlib import Path

OUTPUT = Path(__file__).resolve().parent
S, K, TAU, R, SIGMA = 230., 210., .5, .04545, .25


def norm_a(y):
    if y < 0:
        return 1 - norm_a(-y)
    t = 1 / (1 + .332672527 * y)
    return 1 - (.17401209 * t - .04793922 * t ** 2 + .373927817 * t ** 3) * exp(-y * y / 2)


def norm_b(y):
    if y < 0:
        return 1 - norm_b(-y)
    a = (.127414796, -.142248368, .71070687, -.726576013, .530702714)
    t = 1 / (1 + .231641888 * y)
    return 1 - sum(c * t ** (k + 1) for k, c in enumerate(a)) * exp(-y * y / 2)


def norm_c(y):
    a = (.099792714, .044320135, .009699203, -.000098615, .000581551)
    s = .5 - 1 / (2 * (1 + sum(c * abs(y) ** (k + 1) for k, c in enumerate(a))) ** 8)
    return .5 - s if y < 0 else .5 + s


def norm_d(y, tol=1e-5):
    total, n = 0., 0
    while True:
        term = (-1) ** n * y ** (2 * n + 1) / (factorial(n) * 2 ** n * (2 * n + 1))
        total += term
        n += 1
        if abs(term) / sqrt(2 * pi) < tol:
            return .5 + total / sqrt(2 * pi)


def exact(y):
    return .5 * (1 + erf(y / sqrt(2)))


def call(Phi):
    y = (log(S / K) + (R - SIGMA ** 2 / 2) * TAU) / (SIGMA * sqrt(TAU))
    return S * Phi(y + SIGMA * sqrt(TAU)) - exp(-R * TAU) * K * Phi(y)


def main():
    prices = {name: call(f) for name, f in (("norm_a", norm_a), ("norm_b", norm_b), ("norm_c", norm_c),
                                            ("norm_d", norm_d), ("exact", exact))}
    with (OUTPUT / "SFEBSCopt1.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["approximation", "call_price_EUR"])
        writer.writerows([[k, round(v, 5)] for k, v in prices.items()])
    return prices


if __name__ == "__main__":
    print(main())
