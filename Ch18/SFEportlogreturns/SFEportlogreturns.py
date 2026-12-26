"""Daily log returns of Bayer, BMW, Siemens, Volkswagen and of the portfolio, and their summary statistics (Section 18.2, Table 18.1,
Figure 18.2).

Author: Daniel Traian Pele
"""
import csv
import sys
from pathlib import Path

import numpy as np
from scipy import stats

OUTPUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUTPUT.parent / "SFEclose"))
from SFEclose import STOCKS, portfolio, pyplot, returns, save  # noqa: E402


def main():
    plt = pyplot()
    d, x = returns(list(STOCKS))
    x = np.column_stack([x, portfolio()[1]])
    names = [*STOCKS.values(), "Portfolio"]
    fig, ax = plt.subplots(5, 1, figsize=(5.8, 6), sharex=True, sharey=True, layout="constrained")
    for j, a in enumerate(ax):
        a.plot(d, x[:, j], color="#E84A00" if j == 4 else "#0057D9", lw=.4)
        a.set_ylim(-32, 32)
        a.set_title(names[j], fontsize=8, pad=2)
    ax[2].set_ylabel("log return in %")
    save(fig, OUTPUT / "SFEportlogreturns")
    out = {}
    for j, n in enumerate(names):
        v = x[:, j]
        out[n] = {"min": v.min(), "minday": str(d[v.argmin()]), "max": v.max(), "maxday": str(d[v.argmax()]), "mean": v.mean(), "median": np.median(v), "sd": v.std(ddof=1),
                  "kurt": stats.kurtosis(v, fisher=False), "outside": int((abs(v) > 15).sum()), "n": len(v)}
    out["clipped"] = int((abs(x) > 32).sum())
    with (OUTPUT / "SFEportlogreturns.csv").open("w", newline="") as f:
        c = csv.writer(f)
        c.writerow(["series", *out["Portfolio"]])
        c.writerows([n, *(v if isinstance(v, str) else f"{v:.5g}" for v in out[n].values())] for n in names)
    return out


if __name__ == "__main__":
    print(main())
