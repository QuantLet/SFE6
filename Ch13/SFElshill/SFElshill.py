"""Least squares and Hill estimators of the tail index of daily returns (Section 13.1.1, Tables 13.1 and 13.2).

DAX, FTSE 100 (iShares ETF) and 20 stocks of each market, December 2016 - November 2026 (EODHD, adjusted closing prices).
Upper tail: largest returns, lower tail: largest losses, m = 10, 25 and 50 order statistics.
LS: minus the slope of the regression of log(i/n) on log X_(i), i = 1, ..., m. Hill: maximum likelihood estimator with divisor
m - 1. Asymptotic standard errors: a (2/m)^(1/2) for LS (Gabaix and Ibragimov, 2011) and a m^(-1/2) for Hill.

Author: Daniel Traian Pele
"""
import csv
from pathlib import Path

import numpy as np

OUTPUT = Path(__file__).resolve().parent
SIZES = (10, 25, 50)


def load():
    raw = {}
    with (OUTPUT / "observations.csv").open() as f:
        for r in csv.DictReader(f):
            raw.setdefault(r["series"], []).append(float(r["value"]))
    return {k: np.diff(np.log(v)) for k, v in raw.items()}


def tail(x, m):
    top, n = np.log(np.sort(x)[::-1][:m]), len(x)
    y = np.log(np.arange(1, m + 1) / n)
    slope = np.sum((top - top.mean()) * (y - y.mean())) / np.sum((top - top.mean()) ** 2)
    return -slope, (m - 1) / np.sum(top - top[-1])


def main():
    out = {}
    for name, r in load().items():
        out[name] = {"n": len(r)} | {(side, m): tail(sign * r, m) for side, sign in (("upper", 1), ("lower", -1)) for m in SIZES}
    with (OUTPUT / "SFElshill.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["series", "n", "tail", "m", "LS", "Hill"])
        for name, v in out.items():
            w.writerows([name, v["n"], *k, *(round(float(a), 4) for a in v[k])] for k in v if k != "n")
    return out


if __name__ == "__main__":
    for name, v in main().items():
        print(f"{name:22s}{v['n']}", {k[0][0] + str(k[1]): tuple(round(float(a), 2) for a in x) for k, x in v.items() if k != "n"})
