"""Zero-coupon US Treasury yield curves on three dates (Figure 10.1).

Yields: Gurkaynak-Sack-Wright zero-coupon curve of the Federal Reserve (SVENY, continuously compounded, maturities
1, 2, 3, 5, 7, 10, 20 and 30 years) on 4 January 2021 (steep curve at the zero lower bound), 3 July 2023 (inverted
curve after the 2022-2023 rate hikes) and 27 August 2026 (the reference date of Chapters 1, 7, 8 and 9).

Author: Daniel Traian Pele
"""
import csv
from pathlib import Path

OUTPUT = Path(__file__).resolve().parent
DATES = {"2021-01-04": ("4 January 2021", "#0057D9"), "2023-07-03": ("3 July 2023", "#E84A00"),
         "2026-08-27": ("27 August 2026", "#BA007C")}


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    with (OUTPUT / "observations.csv").open() as f:
        rows = list(csv.DictReader(f))
    curves = {d: sorted((int(r["series"][-2:]), float(r["value"])) for r in rows if r["date"] == d) for d in DATES}
    fig, ax = plt.subplots(figsize=(5.5, 3.2), layout="constrained")
    ax.spines[["top", "right"]].set_visible(False)
    for d, (label, color) in DATES.items():
        m, y = zip(*curves[d])
        ax.plot(m, y, "o-", color=color, lw=1.2, ms=3.5, label=label)
    ax.set_xlabel("Maturity (years)")
    ax.set_ylabel("Zero-coupon yield (%)")
    ax.set_xlim(0, 31)
    fig.legend(loc="outside lower center", ncols=3, frameon=False, fontsize=7.5)
    fig.savefig(OUTPUT / "SFEusycplot.pdf", transparent=True, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(OUTPUT / "SFEusycplot.png", dpi=180, transparent=True)
    plt.close(fig)
    with (OUTPUT / "SFEusycplot.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["maturity_years"] + list(DATES))
        for i in range(len(curves["2026-08-27"])):
            w.writerow([curves["2026-08-27"][i][0]] + [curves[d][i][1] for d in DATES])
    return {d: dict(curves[d]) for d in DATES}


if __name__ == "__main__":
    for d, c in main().items():
        print(d, c)
