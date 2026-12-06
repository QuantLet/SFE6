"""Binomial distribution of the up moves in a 90-step tree for Amazon and its normal approximation.

Author: Daniel Traian Pele
"""
import csv
import datetime as dt
import math
import statistics
from math import comb, exp, floor, log, sqrt
from pathlib import Path
from statistics import NormalDist

import numpy as np

OUTPUT = Path(__file__).resolve().parent


def history(series):
    with (OUTPUT / "observations.csv").open() as data:
        return {row["date"]: float(row["value"]) for row in csv.DictReader(data)
                if row["series"] == series}


def write_csv(name, header, values):
    with (OUTPUT / (name + ".csv")).open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(header)
        writer.writerows(values)


START, END = "2026-08-27", "2026-11-25"
DAYS = (dt.date.fromisoformat(END) - dt.date.fromisoformat(START)).days
T = DAYS / 365
AMZN = history("AMZN.US")
S0, ST = AMZN[START], AMZN[END]
RATE = history("SVENY01")[START] / 100
pretrade = [AMZN[day] for day in sorted(AMZN) if day <= START][-61:]
if len(pretrade) != 61:
    raise ValueError("A full window of 60 daily log returns is required.")
SIGMA = statistics.stdev(math.log(b / a) for a, b in zip(pretrade, pretrade[1:])) * math.sqrt(252)
K = 5 * round(S0 / 5)
N = DAYS                                    # one step per calendar day
DT = T / N
UP = exp(SIGMA * sqrt(DT))                  # Cox-Ross-Rubinstein factors, d = 1/u
DOWN = 1 / UP
P = (exp(RATE * DT) - DOWN) / (UP - DOWN)   # probability of an up move


def axes(xlabel, ylabel):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(5.5, 2.95), layout="constrained")
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    return fig, ax


def save(fig, name):
    import matplotlib.pyplot as plt
    fig.savefig(OUTPUT / (name + ".pdf"), transparent=True, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(OUTPUT / (name + ".png"), dpi=180, transparent=True)
    plt.close(fig)


def main():
    normal = NormalDist()
    m = np.arange(N + 1)
    pmf = np.array([comb(N, k) * P**k * (1 - P)**(N - k) for k in m])
    prices = S0 * UP**(2 * m - N)
    mean, var = N * P, N * P * (1 - P)
    assert abs(pmf.sum() - 1) < 1e-12
    assert abs((m * pmf).sum() - mean) < 1e-9 and abs(((m - mean)**2 * pmf).sum() - var) < 1e-9
    assert abs((prices * pmf).sum() - S0 * exp(RATE * T)) < 1e-8    # tree reproduces the forward price
    # S_T <= K  <=>  X <= x_star
    x_star = floor((N + log(K / S0) / log(UP)) / 2)
    binom_prob = pmf[:x_star + 1].sum()
    normal_prob = normal.cdf((x_star - mean) / sqrt(var))
    normal_prob_cc = normal.cdf((x_star + .5 - mean) / sqrt(var))
    lognormal_prob = normal.cdf((log(K) - log(S0) - (RATE - .5 * SIGMA**2) * T) / (SIGMA * sqrt(T)))
    write_csv("SFEBinomial", ["up_moves", "price_USD", "binomial_probability", "normal_density"],
              zip(m, prices, pmf, np.exp(-(m - mean)**2 / (2 * var)) / sqrt(2 * math.pi * var)))
    summary = {"steps": N, "up": UP, "down": DOWN, "p": P, "mean": mean, "variance": var, "sd": sqrt(var),
               "x_star": x_star, "price_at_x_star": prices[x_star], "price_above": prices[x_star + 1],
               "prob_binomial": binom_prob, "prob_normal": normal_prob, "prob_normal_cc": normal_prob_cc,
               "prob_lognormal": lognormal_prob}
    write_csv("SFEBinomial_summary", list(summary), [list(summary.values())])
    fig, ax = axes("Number of up moves in 90 daily steps", "Probability")
    show = (m >= 20) & (m <= 70)
    ax.bar(m[show], pmf[show], width=.8, color="#0057D9", alpha=.75, label="Binomial B(90, p)")
    grid = np.linspace(20, 70, 501)
    ax.plot(grid, np.exp(-(grid - mean)**2 / (2 * var)) / sqrt(2 * math.pi * var), color="#E84A00",
            label="Normal N(np, np(1-p))")
    ax.axvline(x_star + .5, color="#BA007C", ls="--", lw=1.2, zorder=3, label="Final price at most USD 255 to the left")
    fig.legend(loc="outside lower center", ncols=2, frameon=False, fontsize=8)
    save(fig, "SFEBinomial")
    return summary


if __name__ == "__main__":
    print(main())
