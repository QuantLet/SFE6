"""Test of the expected shortfall above a threshold for a bond portfolio (Section 16.4.2, Table 16.4).

Z = -(change in value) / sigma, threshold u = 80% quantile of N(0,1), statistic sqrt(N(u)) (mean - theta) / sd for the losses that
exceed u; theta under N(0,1) and under t(20). RMA and EMA forecasts of SFEVaRbank.

Author: Daniel Traian Pele
"""
import csv
import sys
from pathlib import Path

import numpy as np
from scipy import stats

OUTPUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUTPUT.parent / "SFEVaRbank"))
from SFEVaRbank import N, ema, portfolios, rma  # noqa: E402

U = stats.norm.ppf(.8)
PERIODS = {"1994": ("1994-01-01", "1994-12-31"), "2022": ("2022-01-01", "2022-12-31"), "all": ("1987-01-01", "2026-12-31")}


def truncated(dist):
    """Mean and standard deviation of Z given Z > U."""
    p = dist.sf(U)
    m = dist.expect(lambda x: x, lb=U, ub=np.inf) / p
    return m, np.sqrt(dist.expect(lambda x: x * x, lb=U, ub=np.inf) / p - m * m)


def statistic(x, theta):
    return np.sqrt(len(x)) * (x.mean() - theta) / x.std(ddof=1)


def main():
    d, Y, w = portfolios()["bonds"]
    normal, t20 = truncated(stats.norm()), truncated(stats.t(20))
    out = {"normal": normal, "t20": t20}
    for m, f in (("EMA", ema), ("RMA", rma)):
        Z = -(Y @ w) / f(Y, w)
        for k, (lo, hi) in PERIODS.items():
            z = Z[(d >= lo) & (d <= hi) & (np.arange(len(d)) >= N)]
            x = np.sort(z[z > U])
            out[k, m] = {"n": len(z), "N": len(x), "theta": x.mean(), "sd": x.std(ddof=1), "t": statistic(x, normal[0]), "t20": statistic(x, t20[0]),
                         "theta1": x[:-1].mean(), "t1": statistic(x[:-1], normal[0]), "t201": statistic(x[:-1], t20[0]), "max": x[-1], "acf_abs": float(np.corrcoef(abs(z[1:]), abs(z[:-1]))[0, 1])}
    with (OUTPUT / "SFEVaResTest.csv").open("w", newline="") as f:
        c = csv.writer(f)
        c.writerow(["period", "method", *out["all", "EMA"]])
        c.writerows([*k, *(f"{x:.6g}" for x in v.values())] for k, v in out.items() if isinstance(k, tuple))
    return out


if __name__ == "__main__":
    for k, v in main().items():
        print(k, {a: round(float(b), 3) for a, b in v.items()} if isinstance(v, dict) else v)
