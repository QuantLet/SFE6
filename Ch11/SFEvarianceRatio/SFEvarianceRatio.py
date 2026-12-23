"""Variance ratio test of Lo and MacKinlay (1988) for the DAX, the FTSE 100 and the Dow Jones (Table 11.7).

For log prices log S_0, ..., log S_n: mu = (log S_n - log S_0)/n,
gamma_0 = sum_{t=1}^n (log S_t - log S_{t-1} - mu)^2/(n-1),
gamma_0(q) = n/{q(n-q)(n-q+1)} sum_{t=q}^n (log S_t - log S_{t-q} - q mu)^2, VQ(q) = gamma_0(q)/gamma_0 - 1.
Under i.i.d. increments sqrt(n) VQ(q) is asymptotically N(0, 2(2q-1)(q-1)/(3q)) (z statistic); the
heteroscedasticity-robust z* of Lo and MacKinlay uses theta(q) = sum_j {2(q-j)/q}^2 delta_j.
Data: daily adjusted closes 1 December 2016 to 30 November 2026 (EODHD; FTSE 100 via the iShares ETF ISF).

Author: Daniel Traian Pele
"""
import csv
from pathlib import Path

import numpy as np

OUTPUT = Path(__file__).resolve().parent
QS = (2, 5, 10, 20)


def variance_ratio(logp, q):
    n = len(logp) - 1
    mu = (logp[-1] - logp[0]) / n
    r = np.diff(logp) - mu
    g0 = np.sum(r ** 2) / (n - 1)
    gq = n / (q * (n - q) * (n - q + 1)) * np.sum((logp[q:] - logp[:-q] - q * mu) ** 2)
    vq = gq / g0 - 1
    z = np.sqrt(n) * vq / np.sqrt(2 * (2 * q - 1) * (q - 1) / (3 * q))
    den = np.sum(r ** 2) ** 2
    theta = sum((2 * (q - j) / q) ** 2 * n * np.sum(r[j:] ** 2 * r[:-j] ** 2) / den for j in range(1, q))
    return vq, z, np.sqrt(n) * vq / np.sqrt(theta)


def main():
    with (OUTPUT / "observations.csv").open() as f:
        rows = list(csv.reader(f))
    names = rows[0][1:]
    res = {}
    for j, name in enumerate(names, start=1):
        logp = np.log([float(r[j]) for r in rows[1:] if r[j] != ""])
        res[name] = {q: variance_ratio(logp, q) for q in QS}
    with (OUTPUT / "SFEvarianceRatio.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["series", "q", "VQ", "z", "z_robust"])
        for name in names:
            for q in QS:
                w.writerow([name, q] + [round(v, 4) for v in res[name][q]])
    return {"names": names, "res": res}


if __name__ == "__main__":
    out = main()
    for name in out["names"]:
        print(name, {q: tuple(round(v, 3) for v in out["res"][name][q]) for q in QS})
