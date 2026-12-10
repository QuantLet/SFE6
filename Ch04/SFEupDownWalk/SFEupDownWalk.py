"""The signs of daily S&P 500 and bitcoin returns as an ordinary random walk, 2017 to 25 November 2026.

Author: Daniel Traian Pele
"""
import csv
import datetime as dt
from pathlib import Path

import numpy as np

OUTPUT = Path(__file__).resolve().parent
LAST = "2026-11-25"
WINDOWS = {"SP500": "2016-12-30", "BTC-USD.CC": "2019-01-01"}   # first close of each series


def history(series):
    with (OUTPUT / "observations.csv").open() as data:
        return {row["date"]: float(row["value"]) for row in csv.DictReader(data)
                if row["series"] == series}


def walk(series):
    prices = history(series)
    days = [d for d in sorted(prices) if WINDOWS[series] <= d <= LAST]
    change = np.diff([prices[d] for d in days])
    up, down, flat = int((change > 0).sum()), int((change < 0).sum()), int((change == 0).sum())
    z = np.sign(change).astype(int)          # +1 up, -1 down, 0 unchanged close
    path = np.concatenate([[0], z.cumsum()])
    n = up + down
    p_hat = up / n                            # share of up moves among the days that moved
    return {"days": days, "path": path, "n": len(z), "up": up, "down": down, "flat": flat, "p_hat": p_hat,
            "final": int(path[-1]), "band_symmetric": 2 * np.sqrt(len(z)),
            # standardized final value under the symmetric walk (p = 1/2), ignoring the few unchanged days
            "z_symmetric": path[-1] / np.sqrt(n)}


def main():
    spx, btc = walk("SP500"), walk("BTC-USD.CC")
    assert spx["up"] + spx["down"] + spx["flat"] == spx["n"]
    with (OUTPUT / "SFEupDownWalk.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["date", "SP500_up_minus_down"])
        writer.writerows(zip(spx["days"], spx["path"]))
    keys = ["n", "up", "down", "flat", "p_hat", "final", "band_symmetric", "z_symmetric"]
    with (OUTPUT / "SFEupDownWalk_summary.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["series"] + keys)
        writer.writerow(["SP500"] + [spx[k] for k in keys])
        writer.writerow(["BTC-USD.CC"] + [btc[k] for k in keys])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(5.5, 2.95), layout="constrained")
    ax.spines[["top", "right"]].set_visible(False)
    dates = [dt.date.fromisoformat(d) for d in spx["days"]]
    t = np.arange(len(dates))
    ax.plot(dates, spx["path"], color="#0057D9", lw=1, label="S&P 500")
    ax.plot(dates, t * (2 * spx["p_hat"] - 1), color="#E84A00", lw=1.2,
            label=rf"Mean $t(2\hat p-1)$, $\hat p={spx['p_hat']:.3f}$")
    ax.plot(dates, 2 * np.sqrt(t), color="grey", ls="--", lw=.8, label="Symmetric walk, ± 2 standard deviations")
    ax.plot(dates, -2 * np.sqrt(t), color="grey", ls="--", lw=.8)
    ax.set(xlabel="Trading day, 3 January 2017 to 25 November 2026", ylabel=r"Up days minus down days $X_t$")
    fig.legend(loc="outside lower center", ncols=2, frameon=False, fontsize=8)
    fig.savefig(OUTPUT / "SFEupDownWalk.pdf", transparent=True, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(OUTPUT / "SFEupDownWalk.png", dpi=180, transparent=True)
    plt.close(fig)
    return {"SP500": {k: spx[k] for k in keys}, "BTC": {k: btc[k] for k in keys}}


if __name__ == "__main__":
    print(main())
