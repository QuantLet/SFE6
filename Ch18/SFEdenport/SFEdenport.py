"""Exceedance probability of the portfolio losses and gains on logarithmic scales, compared with the normal distribution
(Section 18.2, Figure 18.4).

Author: Daniel Traian Pele
"""
import sys
from pathlib import Path

import numpy as np
from scipy import stats

OUTPUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUTPUT.parent / "SFEclose"))
from SFEclose import losses, pyplot, save  # noqa: E402


def main():
    plt = pyplot()
    x = losses()[1]
    n, s = len(x), x.std(ddof=1)
    fig, ax = plt.subplots(figsize=(5.8, 3), layout="constrained")
    p = np.arange(1, n + 1) / n
    for v, c, m, l in ((x, "#0057D9", "o", "losses"), (-x, "#BA007C", "x", "gains")):
        y = -np.sort(-v)
        k = y > .5
        ax.plot(y[k], p[k], m, ms=2.5, mew=.7, color=c, label=l, rasterized=True)
    t = np.linspace(.5, 8, 200)
    ax.plot(t, stats.norm.sf(t / s), color="#E84A00", lw=1.2, label="normal")
    ax.set(xscale="log", yscale="log", xlabel="$x$ in %", ylabel="probability of a value above $x$", ylim=(1e-4, 1))
    ax.set_xticks([.5, 1, 2, 5, 10], ["0.5", "1", "2", "5", "10"])
    ax.minorticks_off()
    ax.legend(frameon=False, fontsize=8)
    save(fig, OUTPUT / "SFEdenport")
    return {"sd": float(s), "above6": int((x > 6).sum()), "normal6": float(n * stats.norm.sf(6 / s))}


if __name__ == "__main__":
    print(main())
