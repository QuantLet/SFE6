"""Normal PP plot and QQ plot of the daily log returns of the portfolio (Section 18.2, Figure 18.3).

Author: Daniel Traian Pele
"""
import sys
from pathlib import Path

import numpy as np
from scipy import stats

OUTPUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUTPUT.parent / "SFEclose"))
from SFEclose import portfolio, pyplot, save  # noqa: E402


def main():
    plt = pyplot()
    x = np.sort(portfolio()[1])
    z = (x - x.mean()) / x.std(ddof=1)
    p = (np.arange(1, len(z) + 1) - .5) / len(z)
    fig, ax = plt.subplots(1, 2, figsize=(5.8, 2.9), layout="constrained")
    ax[0].plot(p, stats.norm.cdf(z), ".", ms=1.5, color="#0057D9", rasterized=True)
    ax[0].plot([0, 1], [0, 1], color="#E84A00", lw=1)
    ax[0].set(xlabel="empirical probability", ylabel="normal probability", xlim=(0, 1), ylim=(0, 1))
    ax[1].plot(stats.norm.ppf(p), z, ".", ms=3, color="#0057D9", rasterized=True)
    ax[1].plot([-4, 4], [-4, 4], color="#E84A00", lw=1)
    ax[1].set(xlabel="normal quantile", ylabel="standardised return")
    save(fig, OUTPUT / "SFEportfolio")
    return {"worst": float(z[0]), "below4": int((z < -4).sum()), "expected4": float(len(z) * stats.norm.cdf(-4))}


if __name__ == "__main__":
    print(main())
