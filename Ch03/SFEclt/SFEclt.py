"""Central limit theorem in the binomial tree: the Amazon call price converges to the Black-Scholes price.

Author: Daniel Traian Pele
"""
import csv
import datetime as dt
import math
import statistics
from math import exp, lgamma, log, sqrt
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
STEPS = np.arange(1, 501)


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


def black_scholes_call():
    normal = NormalDist()
    d1 = (log(S0 / K) + (RATE + .5 * SIGMA**2) * T) / (SIGMA * sqrt(T))
    return S0 * normal.cdf(d1) - K * exp(-RATE * T) * normal.cdf(d1 - SIGMA * sqrt(T))


def binomial_call(n):
    """European call in an n-step Cox-Ross-Rubinstein tree: a discounted binomial expectation."""
    dt_ = T / n
    up = exp(SIGMA * sqrt(dt_))
    p = (exp(RATE * dt_) - 1 / up) / (up - 1 / up)
    m = np.arange(n + 1)
    log_pmf = (np.array([lgamma(n + 1) - lgamma(k + 1) - lgamma(n - k + 1) for k in m])
               + m * log(p) + (n - m) * log(1 - p))
    payoff = np.maximum(S0 * up**(2 * m - n) - K, 0)
    return exp(-RATE * T) * float(np.sum(np.exp(log_pmf) * payoff)), p


def kolmogorov_distance(n):
    """Largest gap between the standardised B(n, p) distribution function and Phi."""
    _, p = binomial_call(n)
    m = np.arange(n + 1)
    log_pmf = (np.array([lgamma(n + 1) - lgamma(k + 1) - lgamma(n - k + 1) for k in m])
               + m * log(p) + (n - m) * log(1 - p))
    cdf = np.cumsum(np.exp(log_pmf))
    z = (m - n * p) / sqrt(n * p * (1 - p))
    phi = np.array([NormalDist().cdf(v) for v in z])
    # the step function jumps at each atom: compare with Phi on both sides of every jump
    return float(max(np.max(np.abs(cdf - phi)), np.max(np.abs(np.concatenate(([0], cdf[:-1])) - phi))))


def main():
    bs = black_scholes_call()
    prices = np.array([binomial_call(n)[0] for n in STEPS])
    errors = prices - bs
    assert abs(prices[0] - 29.03) < .005        # the one-period model of Chapter 2
    assert abs(errors[-1]) < .05 and abs(errors[89]) < .2
    distances = {n: kolmogorov_distance(n) for n in (10, 90, 500)}
    assert distances[10] > distances[90] > distances[500]
    write_csv("SFEclt", ["steps", "binomial_call_USD", "black_scholes_call_USD", "error_USD"],
              zip(STEPS, prices, np.full(len(STEPS), bs), errors))
    summary = {"black_scholes": bs, "price_1": prices[0], "price_10": prices[9], "price_90": prices[89],
               "price_500": prices[-1], "error_90": errors[89], "error_500": errors[-1],
               "distance_10": distances[10], "distance_90": distances[90], "distance_500": distances[500]}
    write_csv("SFEclt_summary", list(summary), [list(summary.values())])
    fig, ax = axes("Number of steps n", "Call price (USD)")
    ax.plot(STEPS, prices, color="#0057D9", lw=.8, label="Binomial tree")
    ax.axhline(bs, color="#E84A00", lw=1.2, label="Black-Scholes")
    ax.scatter([1, 90], [prices[0], prices[89]], color="#BA007C", s=20, zorder=3,
               label="n = 1 (Chapter 2) and n = 90")
    ax.set_xscale("log")
    fig.legend(loc="outside lower center", ncols=3, frameon=False, fontsize=8)
    save(fig, "SFEclt")
    return summary


if __name__ == "__main__":
    print(main())
