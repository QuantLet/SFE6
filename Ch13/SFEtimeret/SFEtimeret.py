"""Daily log returns of the DAX and the FTSE 100, December 2016 - November 2026 (Section 13.1, Figure 13.3).

DAX: performance index, closing values. FTSE 100: adjusted closing prices of the iShares Core FTSE 100 ETF (ISF), which include
dividends, in place of the price index. Source: EODHD.

Author: Daniel Traian Pele
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUTPUT = Path(__file__).resolve().parent


def load():
    raw = {}
    with (OUTPUT / "observations.csv").open() as f:
        for r in csv.DictReader(f):
            raw.setdefault(r["series"], []).append((r["date"], float(r["value"])))
    return {k: (np.array([d for d, _ in v[1:]], dtype="datetime64[D]"), np.diff(np.log([x for _, x in v]))) for k, v in raw.items()}


def main():
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    data = load()
    fig, axes = plt.subplots(2, 1, figsize=(5.5, 3.6), sharex=True, sharey=True, layout="constrained")
    out = {}
    with (OUTPUT / "SFEtimeret.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["date", "series", "return"])
        for ax, (name, (d, r)) in zip(axes, data.items()):
            w.writerows([str(a), name, round(float(b), 10)] for a, b in zip(d, r))
            ax.spines[["top", "right"]].set_visible(False)
            ax.plot(d, 100 * r, color="#0057D9", lw=.5)
            ax.set(title=name, ylabel="Return in %", ylim=(-14, 14), xlim=(d[0], d[-1]))
            z = r - r.mean()
            out[name] = {"n": len(r), "kurt": float(np.mean(z ** 4) / z.var() ** 2), "sd": float(r.std(ddof=1)),
                         "min": (str(d[r.argmin()]), float(r.min())), "max": (str(d[r.argmax()]), float(r.max()))}
    fig.savefig(OUTPUT / "SFEtimeret.pdf", transparent=True, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(OUTPUT / "SFEtimeret.png", dpi=180, transparent=True)
    plt.close(fig)
    return out


if __name__ == "__main__":
    print(main())
