"""Realised quadratic variation of the log S&P 500 per calendar year, from daily, weekly and monthly returns.

For a smooth function the sum of squared increments vanishes as the grid becomes finer; for geometric
Brownian motion it converges to sigma^2 times the length of the period, because (dW_t)^2 = dt. Weekly and
monthly returns are non-overlapping 5- and 21-day log returns that start on the first trading day of the year.
Author: Daniel Traian Pele
"""
import csv
from datetime import date
from pathlib import Path

import numpy as np

OUTPUT = Path(__file__).resolve().parent
STEPS = {"daily": 1, "weekly (5 days)": 5, "monthly (21 days)": 21}
COLORS = ["#0057D9", "#E84A00", "#1A9E5C"]


def load():
    rows = []
    with (OUTPUT / "observations.csv").open() as f:
        for row in csv.DictReader(f):
            rows.append((date.fromisoformat(row["date"]), float(row["value"])))
    return rows


def quadratic_variation(logp, k):
    x = logp[::k]
    return float(np.sum(np.diff(x) ** 2))


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    rows = load()
    years = sorted({d.year for d, _ in rows if d.year >= 2017})
    table = []
    for y in years:
        # the year starts at the last close of the previous year
        idx = [i for i, (d, _) in enumerate(rows) if d.year == y]
        logp = np.log([rows[i][1] for i in [idx[0] - 1] + idx])
        table.append([y, len(idx)] + [quadratic_variation(logp, k) for k in STEPS.values()])
    table = np.array(table, dtype=float)
    full = table[:, 0] < 2026
    ratio = table[full, 2].sum() / table[full, 4].sum()
    with (OUTPUT / "SFEquadVariation.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["year", "trading_days"] + [f"qv_{k}" for k in ("daily", "weekly", "monthly")])
        writer.writerows([[int(r[0]), int(r[1])] + [round(v, 5) for v in r[2:]] for r in table])
    with (OUTPUT / "SFEquadVariation_summary.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["years", "mean_qv_daily", "mean_qv_weekly", "mean_qv_monthly", "ratio_daily_monthly",
                         "qv_daily_2020", "qv_monthly_2020", "qv_daily_2017", "last_date"])
        r20 = table[table[:, 0] == 2020][0]
        r17 = table[table[:, 0] == 2017][0]
        writer.writerow(["2017-2025", *np.round(table[full, 2:].mean(axis=0), 5), round(ratio, 3),
                         round(r20[2], 5), round(r20[4], 5), round(r17[2], 5), rows[-1][0]])
    first = next(d for d, _ in rows if d.year == years[-1])   # the last, possibly incomplete, year
    last = rows[-1][0]
    fig, ax = plt.subplots(figsize=(5.5, 2.95), layout="constrained")
    ax.spines[["top", "right"]].set_visible(False)
    width = .27
    for j, (label, color) in enumerate(zip(STEPS, COLORS)):
        ax.bar(table[:, 0] + (j - 1) * width, table[:, 2 + j], width=width, color=color, label=label.capitalize())
    ax.set(xlabel=f"Calendar year ({years[-1]}: {first.day} {first:%B} to {last.day} {last:%B %Y})", ylabel="Sum of squared log returns",
           xticks=table[:, 0])
    fig.legend(loc="outside lower center", ncols=3, frameon=False, fontsize=8)
    fig.savefig(OUTPUT / "SFEquadVariation.pdf", transparent=True, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(OUTPUT / "SFEquadVariation.png", dpi=180, transparent=True)
    plt.close(fig)
    return {"table": table, "ratio": ratio, "mean": table[full, 2:].mean(axis=0), "first": first, "last": last}


if __name__ == "__main__":
    print(main())
