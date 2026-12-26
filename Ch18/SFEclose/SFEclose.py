"""Closing prices of Bayer, BMW, Siemens and Volkswagen (Section 18.2, Figure 18.1); data of all Quantlets of the chapter.

Author: Daniel Traian Pele
"""
import csv
from pathlib import Path

import numpy as np

OUTPUT = Path(__file__).resolve().parent
STOCKS = {"BAYN": "Bayer", "BMW": "BMW", "SIE": "Siemens", "VOW": "Volkswagen"}
COLORS = ("#0057D9", "#E84A00", "#7A7A7A", "#BA007C")


def prices(names, start="1900-01-01"):
    """Dates and matrix of adjusted closes of series that are observed on the same days."""
    out = {n: {} for n in names}
    with (OUTPUT / "observations.csv").open() as f:
        for r in csv.DictReader(f):
            if r["series"] in out and r["date"] >= start:
                out[r["series"]][r["date"]] = float(r["value"])
    days = sorted(out[names[0]])
    return np.array(days, "datetime64[D]"), np.array([[out[n][d] for n in names] for d in days])


def returns(names, start="1900-01-01"):
    """Dates and daily log returns in percent."""
    d, p = prices(names, start)
    return d[1:], 100 * np.diff(np.log(p), axis=0)


def portfolio():
    """Log returns in percent of the portfolio with equal amounts in the four stocks, rebalanced every day."""
    d, x = returns(list(STOCKS))
    return d, 100 * np.log(np.exp(x / 100).mean(axis=1))


def losses(name="portfolio", start="1900-01-01"):
    """Dates and losses, i.e. negative log returns in percent."""
    if name == "portfolio":
        d, x = portfolio()
        return d, -x
    d, x = returns([name], start)
    return d, -x[:, 0]


def save(fig, file):
    import matplotlib.pyplot as plt
    fig.savefig(f"{file}.pdf", transparent=True, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(f"{file}.png", dpi=200, transparent=True, metadata={"Software": None})
    plt.close(fig)


def pyplot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
    return plt


def main():
    plt = pyplot()
    d, p = prices(list(STOCKS))
    fig, ax = plt.subplots(figsize=(5.8, 3), layout="constrained")
    for j, (n, ls) in enumerate(zip(STOCKS.values(), ("-", "--", ":", "-."))):
        ax.plot(d, p[:, j], ls, color=COLORS[j], lw=1, label=n)
    ax.set_yscale("log")
    ax.set_yticks([5, 10, 20, 50, 100, 200, 500], ["5", "10", "20", "50", "100", "200", "500"])
    ax.minorticks_off()
    ax.set_ylabel("price in EUR")
    ax.legend(frameon=False, ncols=4, loc="lower center", bbox_to_anchor=(.5, 1), fontsize=8)
    save(fig, OUTPUT / "SFEclose")
    return {"n": len(d), "first": str(d[0]), "last": str(d[-1])}


if __name__ == "__main__":
    print(main())
