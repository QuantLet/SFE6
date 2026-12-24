"""Descriptive statistics of four return series (Section 14.7.1, Table 14.4).

Daily log returns in percent, December 2016 - November 2026, dividend-adjusted closes (EODHD); the FTSE 100 is represented by the
iShares Core FTSE 100 ETF.
K is the excess kurtosis, Q2(24) the Ljung-Box statistic of the squared returns with 24 lags.

Author: Daniel Traian Pele
"""
import csv
from pathlib import Path

import numpy as np

OUTPUT = Path(__file__).resolve().parent
SERIES = ("FTSE 100", "BAYER", "SIEMENS", "VOLKSWAGEN")


def load():
    raw = {}
    with (OUTPUT / "observations.csv").open() as f:
        for r in csv.DictReader(f):
            raw.setdefault(r["series"], []).append((r["date"], float(r["value"])))
    return {s: (np.array([d for d, _ in raw[s]][1:]), 100 * np.diff(np.log([x for _, x in raw[s]]))) for s in SERIES}


def main():
    out = {}
    for s, (_, y) in load().items():
        z, n = (y - y.mean()) / y.std(), len(y)
        e = y ** 2 - np.mean(y ** 2)
        r = np.array([e[k:] @ e[:-k] for k in range(1, 25)]) / (e @ e)
        out[s] = {"n": n, "sd": float(y.std(ddof=1)), "min": float(y.min()), "max": float(y.max()), "skew": float(np.mean(z ** 3)),
                  "kurt": float(np.mean(z ** 4) - 3), "q2": float(n * (n + 2) * np.sum(r ** 2 / (n - np.arange(1, 25))))}
    with (OUTPUT / "SFEfdescStat.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["series", *out[SERIES[0]]])
        w.writerows([[s, *(round(x, 6) for x in v.values())] for s, v in out.items()])
    return out


if __name__ == "__main__":
    for k, v in main().items():
        print(k, v)
