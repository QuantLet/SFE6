"""Observed 3-month Treasury bill rate and simulated CIR paths with the estimated parameters (Figure 10.3).

The parameters (a, b, sigma) are the maximum likelihood estimates of SFECIRmle (re-estimated here so that the folder
runs on its own). Three CIR paths start from the first observation (2 January 1998) and use the exact transition
(noncentral chi-square) on the trading-day grid, dt = 1/252, seed 2026.

Author: Daniel Traian Pele
"""
import csv
import datetime as dt
from math import exp, log, sqrt
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import ive

OUTPUT = Path(__file__).resolve().parent
DT, FLOOR = 1 / 252, .0001


def load():
    with (OUTPUT / "observations.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["series"] == "DTB3"]
    return [r["date"] for r in rows], np.array([float(r["value"]) / 100 for r in rows])


def mle(y):
    x0, x1 = y[:-1], y[1:]
    g = np.sum((x1 - x1.mean()) * (x0 - x0.mean())) / np.sum((x0 - x0.mean()) ** 2)
    a = -log(g) / DT
    b = (x1.mean() - g * x0.mean()) / (1 - g)
    s = sqrt(np.mean((x1 - b * (1 - g) - g * x0) ** 2 / (b / (2 * a) * (g - 1) ** 2 - g * (g - 1) / a * x0)))

    def nll(p):
        a, b, s = p
        if a <= 0 or b <= 0 or s <= 0:
            return 1e12
        c = 2 * a / (s ** 2 * (1 - exp(-a * DT)))
        u, v = c * y[:-1] * exp(-a * DT), c * y[1:]
        q = 2 * a * b / s ** 2 - 1
        z = 2 * np.sqrt(u * v)
        return -float(np.sum(log(c) - u - v + q / 2 * np.log(v / u) + np.log(ive(q, z)) + z))
    return minimize(nll, [a, b, s], method="Nelder-Mead",
                    options={"xatol": 1e-10, "fatol": 1e-10, "maxiter": 40000, "maxfev": 80000}).x


def simulate(r0, n, a, b, s, rng):
    c = 2 * a / (s ** 2 * (1 - exp(-a * DT)))
    df = 4 * a * b / s ** 2
    r = np.empty(n)
    r[0] = r0
    for i in range(1, n):
        r[i] = rng.noncentral_chisquare(df, 2 * c * r[i - 1] * exp(-a * DT)) / (2 * c)
    return r


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    dates, raw = load()
    a, b, s = mle(np.maximum(raw, FLOOR))
    rng = np.random.default_rng(2026)
    paths = [simulate(raw[0], len(raw), a, b, s, rng) for _ in range(3)]
    x = [dt.date.fromisoformat(d) for d in dates]
    fig, ax = plt.subplots(figsize=(5.5, 3.2), layout="constrained")
    ax.spines[["top", "right"]].set_visible(False)
    for p, c in zip(paths, ("#0057D9", "#6FA8FF", "#E84A00")):
        ax.plot(x, 100 * p, color=c, lw=.6, label="Simulated CIR path" if c == "#0057D9" else None)
    ax.plot(x, 100 * raw, color="#BA007C", lw=1.0, label="3-month T-bill rate (observed)")
    ax.axhline(100 * b, color="grey", lw=.8, ls="--", label=f"Long-run mean $b={100 * b:.2f}\\%$")
    ax.set_ylabel("Rate (%)")
    ax.xaxis.set_major_locator(mdates.YearLocator(4))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_xlim(x[0], x[-1])
    ax.set_ylim(0, None)
    fig.legend(loc="outside lower center", ncols=3, frameon=False, fontsize=7.5)
    fig.savefig(OUTPUT / "SFEsimCIR.pdf", transparent=True, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(OUTPUT / "SFEsimCIR.png", dpi=180, transparent=True)
    plt.close(fig)
    out = {"a": a, "b": b, "sigma": s, "obs_mean": float(raw.mean()), "obs_max": float(raw.max()),
           "sim_means": [float(p.mean()) for p in paths], "sim_min": float(min(p.min() for p in paths))}
    with (OUTPUT / "SFEsimCIR.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["date", "observed", "path1", "path2", "path3"])
        for i in range(0, len(dates), 21):
            w.writerow([dates[i], raw[i]] + [round(p[i], 6) for p in paths])
    return out


if __name__ == "__main__":
    for k, v in main().items():
        print(k, v)
