"""Sample mean, volatility, skewness and kurtosis of daily bitcoin log returns, 2019 to 25 November 2026.

Author: Daniel Traian Pele
"""
import csv
import math
from pathlib import Path

import numpy as np

OUTPUT = Path(__file__).resolve().parent
FIRST, LAST = "2019-01-01", "2026-11-25"   # bitcoin trades every calendar day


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
    return {"n": len(x), "mean": mu, "sd": sigma,
            "skewness": np.mean((x - mu)**3) / sigma**3, "kurtosis": np.mean((x - mu)**4) / sigma**4}


def main():
    btc = history("BTC-USD.CC")
    days = [d for d in sorted(btc) if FIRST <= d <= LAST]
    daily = np.diff(np.log([btc[d] for d in days]))
    stats = moments(daily)
    stats["annual_vol"] = stats["sd"] * math.sqrt(365)
    assert stats["kurtosis"] > 3
    worst = int(np.argmin(daily))
    stats["worst_return"], stats["worst_day"] = daily[worst], days[worst + 1]
    beyond = np.abs(daily - daily.mean()) > 4 * stats["sd"]
    stats["count_beyond_4sd"] = int(beyond.sum())
    stats["normal_expected_beyond_4sd"] = len(daily) * math.erfc(4 / math.sqrt(2))
    write_csv("SFEbtcReturnMoments", ["date", "log_return"], zip(days[1:], daily))
    keys = ["n", "mean", "sd", "annual_vol", "skewness", "kurtosis", "worst_return", "worst_day",
            "count_beyond_4sd", "normal_expected_beyond_4sd"]
    write_csv("SFEbtcReturnMoments_summary", keys, [[stats[k] for k in keys]])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(5.5, 2.95), layout="constrained")
    ax.set(xlabel="Daily log return of bitcoin", ylabel="Density (log scale)")
    ax.spines[["top", "right"]].set_visible(False)
    edges = np.linspace(-.48, .20, 137)
    ax.hist(daily, bins=edges, density=True, color="#0057D9", alpha=.7,
            label="Daily returns, 2 January 2019 to 25 November 2026")
    grid = np.linspace(edges[0], edges[-1], 800)
    mu, sd = stats["mean"], stats["sd"]
    ax.plot(grid, np.exp(-(grid - mu)**2 / (2 * sd**2)) / (sd * math.sqrt(2 * math.pi)), color="#E84A00",
            label="Normal, same mean and variance")
    ax.set_yscale("log")
    ax.set_ylim(1e-2, 1e2)
    fig.legend(loc="outside lower center", ncols=1, frameon=False, fontsize=8)
    fig.savefig(OUTPUT / "SFEbtcReturnMoments.pdf", transparent=True, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(OUTPUT / "SFEbtcReturnMoments.png", dpi=180, transparent=True)
    plt.close(fig)
    return stats


if __name__ == "__main__":
    print(main())
