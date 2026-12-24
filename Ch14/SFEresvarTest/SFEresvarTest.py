"""V/S and Lobato-Robinson tests for absolute and squared returns (Section 14.7.1, Table 14.5).

Daily log returns in percent, December 2016 - November 2026, dividend-adjusted closes (EODHD); the FTSE 100 is represented by the
iShares Core FTSE 100 ETF.
V/S with q = 5, 10, 30, 60, 110 lags, critical value 0.1869 (5%), rejection of short memory for larger values; Lobato-Robinson
statistic with m = 40, 80, 160, rejection in favour of long memory below -1.645. The returns are included as a control.

Author: Daniel Traian Pele
"""
import csv
from pathlib import Path

import numpy as np

OUTPUT = Path(__file__).resolve().parent
LAGS, BANDS = (5, 10, 30, 60, 110), (40, 80, 160)
SERIES = ("FTSE 100", "BAYER", "SIEMENS", "VOLKSWAGEN")


def load():
    raw = {}
    with (OUTPUT / "observations.csv").open() as f:
        for r in csv.DictReader(f):
            raw.setdefault(r["series"], []).append((r["date"], float(r["value"])))
    return {s: (np.array([d for d, _ in raw[s]][1:]), 100 * np.diff(np.log([x for _, x in raw[s]]))) for s in SERIES}


def long_run(z, q):
    """Newey-West variance of the columns of z (centred), q lags."""
    T = len(z)
    return ((z * z).sum(0) + 2 * sum((1 - j / (q + 1)) * (z[j:] * z[:-j]).sum(0) for j in range(1, q + 1))) / T


def vs(x, q):
    z = x - x.mean(0)
    S = np.cumsum(z, axis=0)
    return S.var(0) / (len(x) * long_run(z, q))


def rs(x, q):
    """R/S with the long-run standard deviation (Lo, 1991), divided by sqrt(T); q = 0 is the classical statistic."""
    z = x - x.mean(0)
    S = np.cumsum(z, axis=0)
    return (S.max(0) - S.min(0)) / np.sqrt(len(x) * long_run(z, q))


def lobrob(x, m):
    T = len(x)
    I = np.abs(np.fft.rfft(x - x.mean(0), axis=0)[1:m + 1]) ** 2 / (2 * np.pi * T)
    z = np.log(np.arange(1, m + 1))
    return np.sqrt(m) * ((z - z.mean()) @ I) / I.sum(0)


def main():
    data = load()
    out = {}
    for name, f in (("r", lambda y: y), ("abs", np.abs), ("sq", np.square)):
        for s, (_, y) in data.items():
            x = f(y)[:, None]
            out[name, s] = {**{("vs", q): float(vs(x, q)[0]) for q in LAGS}, **{("lr", m): float(lobrob(x, m)[0]) for m in BANDS}}
    with (OUTPUT / "SFEresvarTest.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["transformation", "series", "test", "lags_or_bandwidth", "statistic"])
        w.writerows([[n, s, *k, round(v, 6)] for (n, s), d in out.items() for k, v in d.items()])
    return out


if __name__ == "__main__":
    for k, v in main().items():
        print(k, v)
