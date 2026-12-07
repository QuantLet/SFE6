"""Daily EUR/USD and GBP/USD log returns, January 2017 to November 2026 (figure of Exercise 3.4).

Author: Daniel Traian Pele
"""
import csv
from pathlib import Path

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


def main():
    eur, gbp = history("DEXUSEU"), history("DEXUSUK")     # USD per EUR and USD per GBP, noon New York
    days = sorted(set(eur) & set(gbp))
    x1 = np.diff(np.log([eur[d] for d in days]))
    x2 = np.diff(np.log([gbp[d] for d in days]))
    write_csv("SFEfxReturns", ["date", "EURUSD_log_return", "GBPUSD_log_return"], zip(days[1:], x1, x2))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(5.5, 4.2), sharex=True, layout="constrained")
    dates = np.array(days[1:], dtype="datetime64[D]")
    top.plot(dates, x1, color="#0057D9", lw=.4, label="EUR/USD")
    bottom.plot(dates, x2, color="#E84A00", lw=.4, label="GBP/USD")
    limit = 1.05 * max(np.abs(x1).max(), np.abs(x2).max())
    for ax in (top, bottom):
        ax.set_ylabel("Log return")
        ax.set_ylim(-limit, limit)
        ax.spines[["top", "right"]].set_visible(False)
    bottom.set_xlabel("Date")
    legend = fig.legend(loc="outside lower center", ncols=2, frameon=False, fontsize=8)
    for line in legend.get_lines():
        line.set_linewidth(1.5)
    fig.savefig(OUTPUT / "SFEfxReturns.pdf", transparent=True, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(OUTPUT / "SFEfxReturns.png", dpi=180, transparent=True)
    plt.close(fig)
    return {"n": len(x1), "first_day": days[1], "last_day": days[-1]}


if __name__ == "__main__":
    print(main())
