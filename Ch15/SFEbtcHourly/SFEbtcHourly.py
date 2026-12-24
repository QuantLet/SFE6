"""Hourly prices and returns of bitcoin (Section 15.3, Figure 15.1).

BTC/USDT, last trade of every hour, Binance, January 2022 to November 2026.

Author: Daniel Traian Pele
"""
import csv
from pathlib import Path

import numpy as np

OUTPUT = Path(__file__).resolve().parent


def load():
    data = {}
    with (OUTPUT / "observations.csv").open() as f:
        for r in csv.DictReader(f):
            data.setdefault(r["series"], ([], []))
            data[r["series"]][0].append(r["date"])
            data[r["series"]][1].append(float(r["value"]))
    return {k: (np.array(d), np.array(v)) for k, (d, v) in data.items()}


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    t, p = load()["BTC"]
    y = 100 * (p[1:] / p[:-1] - 1)
    x = t.astype("datetime64[m]")
    fig, ax = plt.subplots(2, 1, figsize=(5.5, 3.6), sharex=True, layout="constrained")
    ax[0].plot(x, p / 1000, color="#0057D9", lw=.7)
    ax[0].set_ylabel("Price in 1000 USDT")
    ax[1].plot(x[1:], y, color="#0057D9", lw=.3, rasterized=True)
    ax[1].set_ylabel("Return in %")
    for a in np.ravel(ax):
        a.spines[["top", "right"]].set_visible(False)
    for e in ("pdf", "png"):
        fig.savefig(OUTPUT / f"SFEbtcHourly.{e}", dpi=200, transparent=True, metadata={"CreationDate": None, "ModDate": None} if e == "pdf" else {"Software": None})
    plt.close(fig)
    with (OUTPUT / "SFEbtcHourly.csv").open("w", newline="") as f:
        c = csv.writer(f)
        c.writerow(["time_utc", "return_percent"])
        c.writerows(zip(t[1:], np.round(y, 5)))
    z = y - y.mean()
    return {"n": len(y), "sd": float(y.std()), "min": float(y.min()), "max": float(y.max()), "kurt": float((z ** 4).mean() / (z ** 2).mean() ** 2)}


if __name__ == "__main__":
    for k, v in main().items():
        print(k, v)
