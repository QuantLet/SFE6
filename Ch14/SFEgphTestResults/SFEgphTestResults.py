"""GPH and local Whittle (GSP) estimates of d for absolute and squared returns (Section 14.7.1, Table 14.6).

Daily log returns in percent, December 2016 - November 2026, dividend-adjusted closes (EODHD); the FTSE 100 is represented by the
iShares Core FTSE 100 ETF.
The same bandwidths for both estimators, m = [T^0.5], [T^0.6], [T^0.7], [T^0.8]; asymptotic standard errors pi/sqrt(24 m) and 1/(2 sqrt(m)).

Author: Daniel Traian Pele
"""
import csv
from pathlib import Path

import numpy as np

OUTPUT = Path(__file__).resolve().parent
BANDS = (.5, .6, .7, .8)
SERIES = ("FTSE 100", "BAYER", "SIEMENS", "VOLKSWAGEN")


def load():
    raw = {}
    with (OUTPUT / "observations.csv").open() as f:
        for r in csv.DictReader(f):
            raw.setdefault(r["series"], []).append((r["date"], float(r["value"])))
    return {s: (np.array([d for d, _ in raw[s]][1:]), 100 * np.diff(np.log([x for _, x in raw[s]]))) for s in SERIES}


def periodogram(x):
    """x: (T, series). Fourier frequencies and ordinates j = 1,...,[T/2]."""
    T = len(x)
    I = np.abs(np.fft.rfft(x - x.mean(0), axis=0)[1:T // 2 + 1]) ** 2 / (2 * np.pi * T)
    return 2 * np.pi * np.arange(1, T // 2 + 1) / T, I


def gph(lam, I, m):
    """Log-periodogram regression of Geweke and Porter-Hudak; asymptotic standard error pi/sqrt(24 m)."""
    X = np.log(4 * np.sin(lam[:m] / 2) ** 2)
    z = X - X.mean()
    return -(z @ np.log(I[:m])) / (z @ z)


def gsp(lam, I, m):
    """Local Whittle estimator of Robinson; asymptotic standard error 1/(2 sqrt(m)). Golden section on (-0.5, 1)."""
    l, I = np.log(lam[:m])[:, None], I[:m]
    R = lambda d: np.log(np.mean(I * np.exp(2 * d * l), axis=0)) - 2 * d * l.mean()
    a, b, g = np.full(I.shape[1], -.5), np.full(I.shape[1], 1.), (5 ** .5 - 1) / 2
    for _ in range(40):
        c, e = b - g * (b - a), a + g * (b - a)
        left = R(c) < R(e)
        a, b = np.where(left, a, c), np.where(left, e, b)
    return (a + b) / 2


def main():
    data, out = load(), {}
    for name, f in (("r", lambda y: y), ("abs", np.abs), ("sq", np.square)):
        for s, (_, y) in data.items():
            lam, I = periodogram(f(y)[:, None])
            for b in BANDS:
                m = int(len(y) ** b)
                out[name, s, b] = {"m": m, "gph": float(gph(lam, I, m)[0]), "gsp": float(gsp(lam, I, m)[0]), "se_gph": float(np.pi / np.sqrt(24 * m)), "se_gsp": float(.5 / np.sqrt(m))}
    with (OUTPUT / "SFEgphTestResults.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["transformation", "series", "exponent", "m", "gph", "gsp", "se_gph", "se_gsp"])
        w.writerows([[*k, *(round(x, 6) for x in v.values())] for k, v in out.items()])
    return out


if __name__ == "__main__":
    for k, v in main().items():
        print(k, v)
