"""Normal QQ plots of the change in value of a bond portfolio divided by its VaR forecast, RMA and EMA, 1994 and 2022
(Section 16.4.1, Figure 16.2).

Author: Daniel Traian Pele
"""
import csv
import sys
from pathlib import Path

import numpy as np
from scipy import stats

OUTPUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUTPUT.parent / "SFEVaRbank"))
from SFEVaRbank import Z99, ema, portfolios, rma  # noqa: E402


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    d, Y, w = portfolios()["bonds"]
    fig, ax = plt.subplots(2, 2, figsize=(5.5, 5), sharex=True, sharey=True, layout="constrained")
    rows, out = [], {}
    for i, y in enumerate(("1994", "2022")):
        k = np.array([x[:4] == y for x in d])
        for j, (m, f) in enumerate((("RMA", rma), ("EMA", ema))):
            x = np.sort((Y @ w)[k] / (Z99 * f(Y, w)[k]))
            q = stats.norm.ppf((np.arange(1, len(x) + 1) - .5) / len(x)) / Z99
            a = ax[i, j]
            a.axhspan(-1, 1, color="#EDEDED", lw=0)
            a.plot([-1.3, 1.3], [-1.3, 1.3], color="black", lw=.8)
            a.plot(q, x, ".", color=("#0057D9", "#E84A00")[j], ms=3)
            a.set_title(f"{m}, {y}", fontsize=9)
            a.spines[["top", "right"]].set_visible(False)
            rows += [(y, m, f"{b:.5f}", f"{c:.5f}") for b, c in zip(q, x)]
            out[y, m] = {"sd": float(x.std()), "outside": int((abs(x) > 1).sum()), "min": float(x[0]), "max": float(x[-1]), "n": len(x)}
    for a in ax[1]:
        a.set_xlabel("Normal quantile / 2.33")
    for a in ax[:, 0]:
        a.set_ylabel("P/L divided by VaR")
    for e in ("pdf", "png"):
        fig.savefig(OUTPUT / f"SFEVaRqqplot.{e}", dpi=200, transparent=True, metadata={"CreationDate": None, "ModDate": None} if e == "pdf" else {"Software": None})
    plt.close(fig)
    with (OUTPUT / "SFEVaRqqplot.csv").open("w", newline="") as f:
        c = csv.writer(f)
        c.writerow(["year", "method", "normal_quantile", "ratio"])
        c.writerows(rows)
    return out


if __name__ == "__main__":
    for k, v in main().items():
        print(k, v)
