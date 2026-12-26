"""Empirical mean excess function of the portfolio losses and of the losses of bitcoin, and the functions implied by the generalised
Pareto distribution and by the Hill estimator (Section 18.3.2, Figure 18.13).

Author: Daniel Traian Pele
"""
import sys
from pathlib import Path

import numpy as np

OUTPUT = Path(__file__).resolve().parent
for _n in ("SFEclose", "SFEtailGPareto", "SFEhillquantile"):
    sys.path.insert(0, str(OUTPUT.parent / _n))
from SFEclose import losses, pyplot, save  # noqa: E402
from SFEhillquantile import hill  # noqa: E402
from SFEtailGPareto import excesses, gpd_fit  # noqa: E402


def mean_excess(x):
    """Order statistics X^(2) >= X^(3) >= ... and the empirical mean excess function at these points."""
    s = -np.sort(-x)
    k = np.arange(1, len(s))
    return s[1:], np.cumsum(s)[:-1] / k - s[1:]


def main():
    plt = pyplot()
    fig, ax = plt.subplots(1, 2, figsize=(5.8, 2.9), layout="constrained")
    out = {}
    for a, n, t in zip(ax, ("portfolio", "BTC"), ("portfolio", "bitcoin")):
        x = losses(n)[1]
        k = round(.05 * len(x))
        u, e = mean_excess(x)
        keep = (u > 0) & (np.arange(len(u)) >= 4)          # the four largest thresholds are left out
        ax_u = np.linspace(excesses(x, k)[0], u[keep].max(), 50)
        th, y = excesses(x, k)
        g, b = gpd_fit(y)
        h = 1 / hill(x, k)
        a.plot(u[keep], e[keep], ".", ms=2.5, color="#7A7A7A", rasterized=True)
        a.plot(ax_u, (b + g * (ax_u - th)) / (1 - g), color="#0057D9", lw=1.3)
        a.plot(ax_u, h / (1 - h) * ax_u, "--", color="#E84A00", lw=1.3)
        a.set(xlabel="threshold $u$ in %", ylim=(0, None))
        a.set_title(t, fontsize=9)
        out[n] = {"gamma": g, "hill": h}
    ax[0].set_ylabel("mean excess in %")
    save(fig, OUTPUT / "SFEMeanExcessFun")
    return out


if __name__ == "__main__":
    print(main())
