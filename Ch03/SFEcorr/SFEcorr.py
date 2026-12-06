"""Covariance and correlation of daily Amazon and S&P 500 log returns, May to November 2026.

Author: Daniel Traian Pele
"""
import csv
import math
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
    amzn, spx = history("AMZN.US"), history("SP500")
    days = sorted(set(amzn) & set(spx))            # trading days with both closes
    x1 = np.diff(np.log([amzn[d] for d in days]))
    x2 = np.diff(np.log([spx[d] for d in days]))
    n = len(x1)
    # divisor n, as for the variance estimator of Section 3.2
    var1, var2 = np.mean((x1 - x1.mean())**2), np.mean((x2 - x2.mean())**2)
    cov = np.mean((x1 - x1.mean()) * (x2 - x2.mean()))
    corr = cov / math.sqrt(var1 * var2)
    assert abs(corr - np.corrcoef(x1, x2)[0, 1]) < 1e-12
    var_sum = np.mean((x1 + x2 - (x1 + x2).mean())**2)
    assert abs(var_sum - (var1 + var2 + 2 * cov)) < 1e-15
    beta = cov / var2
    write_csv("SFEcorr", ["date", "AMZN_log_return", "SP500_log_return"], zip(days[1:], x1, x2))
    summary = {"n": n, "first_day": days[1], "last_day": days[-1], "var_amzn": var1, "var_spx": var2,
               "cov": cov, "corr": corr, "var_sum": var_sum, "var_sum_if_independent": var1 + var2,
               "vol_amzn": math.sqrt(252 * var1), "vol_spx": math.sqrt(252 * var2), "beta": beta}
    write_csv("SFEcorr_summary", list(summary), [list(summary.values())])
    fig, ax = axes("Daily log return of the S&P 500", "Daily log return of Amazon")
    ax.scatter(x2, x1, s=10, color="#0057D9", alpha=.75, label="Trading days, May to November 2026")
    grid = np.linspace(x2.min(), x2.max(), 2)
    ax.plot(grid, x1.mean() + beta * (grid - x2.mean()), color="#E84A00",
            label="Least-squares line, slope Cov/Var")
    ax.axhline(0, color="0.8", lw=.6)
    ax.axvline(0, color="0.8", lw=.6)
    fig.legend(loc="outside lower center", ncols=2, frameon=False, fontsize=8)
    save(fig, "SFEcorr")
    return summary


if __name__ == "__main__":
    print(main())
