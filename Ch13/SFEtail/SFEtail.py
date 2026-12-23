"""Tail of the empirical distribution of DAX and FTSE 100 returns on log-log scale (Section 13.1.1, Figure 13.4).

Empirical relative frequency i/n against the i-th largest return (or loss), the 100 largest observations, with the least squares
line through the m = 25 largest ones. Data as in SFEtimeret.

Author: Daniel Traian Pele
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUTPUT = Path(__file__).resolve().parent
M, SHOW = 25, 100


def load():
    raw = {}
    with (OUTPUT / "observations.csv").open() as f:
        for r in csv.DictReader(f):
            raw.setdefault(r["series"], []).append(float(r["value"]))
    return {k: np.diff(np.log(v)) for k, v in raw.items()}


def main():
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.7), sharex=True, sharey=True, layout="constrained")
    out, rows = {}, []
    for ax, (name, r) in zip(axes, load().items()):
        ax.spines[["top", "right"]].set_visible(False)
        for sign, side, c, mark in ((1, "returns", "#0057D9", "o"), (-1, "losses", "#E84A00", "s")):
            x = np.log(np.sort(sign * r)[::-1][:SHOW])
            y = np.log(np.arange(1, SHOW + 1) / len(r))
            b, a = np.polyfit(x[:M], y[:M], 1)
            out[name, side] = float(-b)
            rows += [(name, side, i + 1, x[i], y[i]) for i in range(SHOW)]
            ax.plot(x, y, mark, color=c, ms=2.5, mfc="none", mew=.7, label=side)
            g = np.array([x[M - 1] - .15, x[0] + .1])
            ax.plot(g, a + b * g, color=c, lw=1)
        ax.set(title=name, xlabel=r"$\log X_{(i)}$")
    axes[0].set_ylabel(r"$\log (i/n)$")
    axes[0].legend(frameon=False, fontsize=8)
    with (OUTPUT / "SFEtail.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["series", "tail", "i", "log_x", "log_frequency"])
        w.writerows([*r[:3], round(float(r[3]), 6), round(float(r[4]), 6)] for r in rows)
    fig.savefig(OUTPUT / "SFEtail.pdf", transparent=True, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(OUTPUT / "SFEtail.png", dpi=180, transparent=True)
    plt.close(fig)
    return out


if __name__ == "__main__":
    print(main())
