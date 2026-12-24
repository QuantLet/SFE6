"""Descriptive statistics of DAX and FTSE 100 returns on common trading days (Section 13.4.5, Table 13.7).

Daily log returns, December 2016 - November 2026 (EODHD; FTSE 100 represented by the iShares ETF). Returns are computed from the
closing values of days on which both markets were open.

Author: Daniel Traian Pele
"""
import csv
from pathlib import Path

import numpy as np

OUTPUT = Path(__file__).resolve().parent


def load():
    raw = {}
    with (OUTPUT / "observations.csv").open() as f:
        for r in csv.DictReader(f):
            raw.setdefault(r["series"], {})[r["date"]] = float(r["value"])
    days = sorted(raw["DAX"].keys() & raw["FTSE 100"].keys())
    return np.array(days[1:]), np.diff(np.log([[raw["DAX"][d], raw["FTSE 100"][d]] for d in days]), axis=0)


def main():
    _, r = load()
    out = {"n": len(r), "corr": float(np.corrcoef(r.T)[0, 1])}
    for j, s in enumerate(("DAX", "FTSE 100")):
        x = r[:, j]
        out[s] = {"min": float(x.min()), "max": float(x.max()), "mean": float(x.mean()), "median": float(np.median(x)), "sd": float(x.std(ddof=1)),
                  "se": float(x.std(ddof=1) / len(x) ** .5)}
    with (OUTPUT / "SFEmvol01.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["series", *out["DAX"]])
        w.writerows([s, *(round(v, 8) for v in out[s].values())] for s in ("DAX", "FTSE 100"))
    return out


if __name__ == "__main__":
    print(main())
