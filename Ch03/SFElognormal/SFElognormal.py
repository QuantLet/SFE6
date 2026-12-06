"""Lognormal distribution of the Amazon price at the expiry of the Chapter 1 options.

Author: Daniel Traian Pele
"""
import csv
import datetime as dt
import math
import statistics
from math import exp, log, sqrt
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
# Parameters of log S_T under the Black-Scholes model with drift r (Chapters 1 and 2).
MU = log(S0) + (RATE - .5 * SIGMA**2) * T
SD = SIGMA * sqrt(T)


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


def density(x):
    """Lognormal density with parameters MU and SD**2."""
    return np.exp(-(np.log(x) - MU)**2 / (2 * SD**2)) / (x * SD * sqrt(2 * math.pi))


def main():
    normal = NormalDist()
    mean = exp(MU + .5 * SD**2)
    sd = sqrt(exp(2 * MU + SD**2) * (exp(SD**2) - 1))
    assert abs(mean - S0 * exp(RATE * T)) < 1e-9          # mean equals the forward price
    z = normal.inv_cdf(.975)
    lower, upper = exp(MU - z * SD), exp(MU + z * SD)
    prob_below_k = normal.cdf((log(K) - MU) / SD)
    quantile_close = normal.cdf((log(ST) - MU) / SD)
    grid = np.linspace(80, 520, 4401)
    p = density(grid)
    step = grid[1] - grid[0]
    assert abs(np.sum(p) * step - 1) < 2e-3 and abs(np.sum(grid * p) * step - mean) < .5
    normal_p = np.exp(-(grid - mean)**2 / (2 * sd**2)) / (sd * sqrt(2 * math.pi))
    write_csv("SFElognormal", ["price_USD", "lognormal_density", "normal_density_same_moments"],
              zip(grid[::10], p[::10], normal_p[::10]))
    summary = {"mu": MU, "sd_log": SD, "mean": mean, "sd": sd, "median": exp(MU), "mode": exp(MU - SD**2),
               "lower95": lower, "upper95": upper, "prob_below_strike": prob_below_k,
               "prob_above_strike": 1 - prob_below_k, "close_quantile": quantile_close,
               "skewness": (exp(SD**2) + 2) * sqrt(exp(SD**2) - 1)}
    write_csv("SFElognormal_summary", list(summary), [list(summary.values())])
    fig, ax = axes("Amazon price on 25 November 2026 (USD)", "Density")
    ax.plot(grid, p, color="#0057D9", label="Lognormal")
    ax.plot(grid, normal_p, color="#E84A00", ls="--", lw=1, label="Normal, same mean and variance")
    band = (grid >= lower) & (grid <= upper)
    ax.fill_between(grid[band], p[band], color="#0057D9", alpha=.12, lw=0, label="Central 95% interval")
    ax.axvline(K, color="0.6", ls=":", lw=.8)
    ax.text(K, ax.get_ylim()[1] * .97, " K = 255", color="0.4", fontsize=8, va="top")
    ax.scatter([ST], [float(density(np.array([ST]))[0])], color="#BA007C", s=22, zorder=3,
               label="Observed close")
    ax.set_xlim(grid[0], grid[-1])
    ax.set_ylim(bottom=0)
    fig.legend(loc="outside lower center", ncols=2, frameon=False, fontsize=8)
    save(fig, "SFElognormal")
    return summary


if __name__ == "__main__":
    print(main())
