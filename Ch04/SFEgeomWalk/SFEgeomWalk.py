"""The 90-step Amazon tree of Chapter 3 as a geometric binomial random walk.

Author: Daniel Traian Pele
"""
import csv
import datetime as dt
import math
import statistics
from math import exp, sqrt
from pathlib import Path

OUTPUT = Path(__file__).resolve().parent
START, END = "2026-08-27", "2026-11-25"


def history(series):
    with (OUTPUT / "observations.csv").open() as data:
        return {row["date"]: float(row["value"]) for row in csv.DictReader(data)
                if row["series"] == series}


AMZN = history("AMZN.US")
S0 = AMZN[START]
RATE = history("SVENY01")[START] / 100
N = (dt.date.fromisoformat(END) - dt.date.fromisoformat(START)).days      # one step per calendar day
DT = N / 365 / N
pretrade = [AMZN[day] for day in sorted(AMZN) if day <= START][-61:]
SIGMA = statistics.stdev(math.log(b / a) for a, b in zip(pretrade, pretrade[1:])) * math.sqrt(252)
UP = exp(SIGMA * sqrt(DT))
DOWN = 1 / UP


def main():
    p_stable = 1 / (UP + 1)                                 # E[R_k] = 1 for a recombining walk
    assert abs(p_stable - (1 - DOWN) / (UP - DOWN)) < 1e-12
    p_rn = (exp(RATE * DT) - DOWN) / (UP - DOWN)           # E[R_k] = e^{r dt}, Chapter 3
    mean_r = (UP - DOWN) * p_rn + DOWN
    expected_final = S0 * mean_r**N
    assert abs(expected_final - S0 * exp(RATE * N * DT)) < 1e-8
    # log X_t is an ordinary binomial process with increments +-log u
    log_mean_stable = N * (p_stable - (1 - p_stable)) * math.log(UP)
    summary = {"spot_start": S0, "steps": N, "sigma": SIGMA, "up": UP, "down": DOWN, "p_stable": p_stable,
               "p_risk_neutral": p_rn, "mean_relative_increment": mean_r, "expected_final": expected_final,
               "median_final_stable": S0 * exp(log_mean_stable)}
    with (OUTPUT / "SFEgeomWalk_summary.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(list(summary))
        writer.writerow(list(summary.values()))
    return summary


if __name__ == "__main__":
    print(main())
