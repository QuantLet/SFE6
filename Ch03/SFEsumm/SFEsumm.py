"""Volatility, skewness and kurtosis of monthly DAX log returns (Example 3.1).

Author: Daniel Traian Pele
"""
import csv
import math
from pathlib import Path

import numpy as np

OUTPUT = Path(__file__).resolve().parent
FIRST_MONTH, LAST_MONTH = "2005-12", "2026-11"   # month-end closes; returns January 2006 to November 2026


def history(series):
    with (OUTPUT / "observations.csv").open() as data:
        return {row["date"]: float(row["value"]) for row in csv.DictReader(data)
                if row["series"] == series}


def write_csv(name, header, values):
    with (OUTPUT / (name + ".csv")).open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(header)
        writer.writerows(values)


def moments(x):
    """Estimators of Section 3.3, with divisor n as in the text."""
    mu = x.mean()
    sigma = math.sqrt(np.mean((x - mu)**2))
    return {"n": len(x), "mean": mu, "sd": sigma, "annual_vol": sigma * math.sqrt(12),
            "skewness": np.mean((x - mu)**3) / sigma**3, "kurtosis": np.mean((x - mu)**4) / sigma**4}


def main():
    dax = history("GDAXI.INDX")
    month_end = {}
    for day in sorted(dax):
        month_end[day[:7]] = (day, dax[day])                 # last available close in each month
    months = [m for m in sorted(month_end) if FIRST_MONTH <= m <= LAST_MONTH]
    expected = (int(LAST_MONTH[:4]) - int(FIRST_MONTH[:4])) * 12 + int(LAST_MONTH[5:]) - int(FIRST_MONTH[5:]) + 1
    if len(months) != expected:
        raise ValueError(f"Need month-end closes for every month {FIRST_MONTH} to {LAST_MONTH}.")
    closes = np.array([month_end[m][1] for m in months])
    returns = np.diff(np.log(closes))
    stats = moments(returns)
    worst = int(np.argmin(returns))
    stats["worst_return"], stats["worst_month"] = returns[worst], months[worst + 1]
    best = int(np.argmax(returns))
    stats["best_return"], stats["best_month"] = returns[best], months[best + 1]
    write_csv("SFEsumm", ["month", "month_end_date", "close", "log_return"],
              [[m, month_end[m][0], month_end[m][1], r] for m, r in zip(months[1:], returns)])
    write_csv("SFEsumm_summary", list(stats), [list(stats.values())])
    return stats


if __name__ == "__main__":
    print(main())
