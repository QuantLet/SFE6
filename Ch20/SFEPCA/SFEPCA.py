"""Loadings of the first three principal components of the changes of implied volatilities (Section 20.2, Figure 20.3).

Author: Daniel Traian Pele
"""
import sys
from pathlib import Path

import numpy as np

OUTPUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUTPUT.parent / "SFEVolaPCA"))
from SFEVolaPCA import BLUE, DAYS, GREY, MONTHS, PINK, RED, pca, pyplot, save, vdax, vix, write  # noqa: E402


def main():
    plt = pyplot()
    fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.7), layout="constrained", sharey=True)
    out, rows = {}, []
    for a, name, t, x in ((ax[0], "VDAX", MONTHS, vdax()), (ax[1], "S&P 500", DAYS, vix()[1])):
        lam, g = pca(np.diff(x, axis=0))
        for k, (c, s) in enumerate(zip((BLUE, RED, PINK), ("-", "--", "-."))):
            a.plot(t, g[:, k], s, marker="o", ms=3, lw=1.2, color=c, label=f"component {k + 1}")
            rows += [(name, k + 1, int(m), float(v)) for m, v in zip(t, g[:, k])]
        a.axhline(0, color=GREY, lw=.6)
        # slope of the daily changes in log volatility against log maturity: size of the first component relative to the level
        rel = g[:, 0] / x.mean(axis=0)
        out[name] = {"lam": lam, "g": g, "decay": float(np.polyfit(np.log(t), np.log(rel), 1)[0]), "decay_level": float(np.polyfit(np.log(t), np.log(g[:, 0]), 1)[0])}
    ax[0].set(title="VDAX, 1996-1997", xlabel="months to maturity", ylabel="loading", xticks=MONTHS[[0, 2, 3, 4, 5, 6, 7]])
    ax[1].set(title="S&P 500, 2011-2026", xlabel="days to maturity", xticks=(9, 93, 184, 365))
    ax[1].legend(frameon=False, fontsize=8)
    save(fig, OUTPUT / "SFEPCA")
    write(OUTPUT / "SFEPCA.csv", ["index", "component", "maturity", "loading"], rows)
    return out


if __name__ == "__main__":
    for k, v in main().items():
        print(k, v)
