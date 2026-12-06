"""Sample mean, volatility, skewness and kurtosis of daily and monthly S&P 500 log returns.

Author: Daniel Traian Pele
"""
import csv
import math
from pathlib import Path

import numpy as np

OUTPUT = Path(__file__).resolve().parent
FIRST, LAST = "2016-12-30", "2026-11-25"   # closes: returns cover January 2017 to 25 November 2026


def history(series):
    with (OUTPUT / "observations.csv").open() as data:
        return {row["date"]: float(row["value"]) for row in csv.DictReader(data)
                if row["series"] == series}


def write_csv(name, header, values):
    with (OUTPUT / (name + ".csv")).open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(header)
        writer.writerows(values)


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


def moments(x):
    """Estimators of Section 3.3, with divisor n as in the text."""
    mu = x.mean()
    sigma = math.sqrt(np.mean((x - mu)**2))
    return {"n": len(x), "mean": mu, "sd": sigma,
            "skewness": np.mean((x - mu)**3) / sigma**3, "kurtosis": np.mean((x - mu)**4) / sigma**4}


def main():
    spx = history("SP500")
    days = [d for d in sorted(spx) if FIRST <= d <= LAST]
    closes = np.array([spx[d] for d in days])
    daily = np.diff(np.log(closes))
    month_end = {}
    for d in sorted(spx):
        if d <= LAST:
            month_end[d[:7]] = spx[d]                       # last available close in each month
    months = [m for m in sorted(month_end) if "2016-12" <= m <= "2026-11"]
    monthly = np.diff(np.log([month_end[m] for m in months]))
    stats = {"daily": moments(daily), "monthly": moments(monthly)}
    stats["daily"]["annual_vol"] = stats["daily"]["sd"] * math.sqrt(252)
    stats["monthly"]["annual_vol"] = stats["monthly"]["sd"] * math.sqrt(12)
    assert stats["daily"]["kurtosis"] > stats["monthly"]["kurtosis"] > 3
    worst = int(np.argmin(daily))
    stats["daily"]["worst_return"], stats["daily"]["worst_day"] = daily[worst], days[worst + 1]
    beyond = np.abs(daily - daily.mean()) > 4 * stats["daily"]["sd"]
    stats["daily"]["count_beyond_4sd"] = int(beyond.sum())
    # probability of |Z| > 4 under the normal law, times n
    stats["daily"]["normal_expected_beyond_4sd"] = len(daily) * math.erfc(4 / math.sqrt(2))
    write_csv("SFEreturnMoments", ["date", "log_return"], zip(days[1:], daily))
    keys = ["n", "mean", "sd", "annual_vol", "skewness", "kurtosis"]
    write_csv("SFEreturnMoments_summary", ["frequency"] + keys, [[f] + [stats[f][k] for k in keys] for f in stats])
    fig, ax = axes("Daily log return of the S&P 500", "Density (log scale)")
    edges = np.linspace(-.13, .10, 93)
    ax.hist(daily, bins=edges, density=True, color="#0057D9", alpha=.7, label="Daily returns 2017-2026")
    grid = np.linspace(edges[0], edges[-1], 600)
    mu, sd = stats["daily"]["mean"], stats["daily"]["sd"]
    ax.plot(grid, np.exp(-(grid - mu)**2 / (2 * sd**2)) / (sd * math.sqrt(2 * math.pi)), color="#E84A00",
            label="Normal, same mean and variance")
    ax.set_yscale("log")
    ax.set_ylim(1e-2, 1e2)
    fig.legend(loc="outside lower center", ncols=2, frameon=False, fontsize=8)
    save(fig, "SFEreturnMoments")
    return stats


if __name__ == "__main__":
    print(main())
