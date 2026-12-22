"""Four approximations of the standard normal distribution function compared with the exact value.

a) and b) are formulas 26.2.16 and 26.2.17 of Abramowitz and Stegun (1964), written with exp(-y^2/2)
   instead of the normal density; they hold for y >= 0, and Phi(y) = 1 - Phi(-y) gives y < 0.
c) is a rational approximation with absolute error below 8.4e-6, largest near |y| = 0.89
   (a_5 = 0.000581551; the fifth edition printed 0.00581551).
d) is the Taylor series of Phi around 0; it stops after the first term that changes Phi by less than 1e-5.

Author: Daniel Traian Pele
"""
import csv
from math import erf, exp, factorial, pi, sqrt
from pathlib import Path

OUTPUT = Path(__file__).resolve().parent


def exact(y):
    return .5 * (1 + erf(y / sqrt(2)))


def norm_a(y):
    if y < 0:
        return 1 - norm_a(-y)
    b, a = .332672527, (.17401209, -.04793922, .373927817)
    t = 1 / (1 + b * y)
    return 1 - sum(c * t ** (k + 1) for k, c in enumerate(a)) * exp(-y * y / 2)


def norm_b(y):
    if y < 0:
        return 1 - norm_b(-y)
    b, a = .231641888, (.127414796, -.142248368, .71070687, -.726576013, .530702714)
    t = 1 / (1 + b * y)
    return 1 - sum(c * t ** (k + 1) for k, c in enumerate(a)) * exp(-y * y / 2)


def norm_c(y):
    a = (.099792714, .044320135, .009699203, -.000098615, .000581551)
    t = abs(y)
    s = .5 - 1 / (2 * (1 + sum(c * t ** (k + 1) for k, c in enumerate(a))) ** 8)
    return .5 - s if y < 0 else .5 + s


def norm_d(y, tol=1e-5):
    total, n = 0., 0
    while True:
        term = (-1) ** n * y ** (2 * n + 1) / (factorial(n) * 2 ** n * (2 * n + 1))
        total += term
        n += 1
        if abs(term) / sqrt(2 * pi) < tol:   # stop after the first term that changes Phi by less than tol
            return .5 + total / sqrt(2 * pi), n


def main():
    rows = []
    for i in range(11):
        y = 1 + i / 10
        d, n = norm_d(y)
        rows.append([y, norm_a(y), norm_b(y), norm_c(y), d, n, exact(y)])
    with (OUTPUT / "SFENormalApprox.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["y", "norm_a", "norm_b", "norm_c", "norm_d", "terms", "exact"])
        writer.writerows([[f"{r[0]:.1f}"] + [f"{v:.10f}" for v in r[1:5]] + [r[5], f"{r[6]:.10f}"] for r in rows])
    grid = [k / 100 for k in range(-500, 501)]
    err = {name: max(abs(f(y) - exact(y)) for y in grid) for name, f in
           (("a", norm_a), ("b", norm_b), ("c", norm_c))}
    return {"rows": rows, "max_err": err}


if __name__ == "__main__":
    out = main()
    for r in out["rows"]:
        print(" ".join(f"{v:.10f}" if isinstance(v, float) else str(v) for v in r))
    print(out["max_err"])
