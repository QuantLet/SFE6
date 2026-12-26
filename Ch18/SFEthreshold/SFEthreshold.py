"""Choice of the threshold: estimates of gamma and of the 99.9% Value at Risk of the portfolio as functions of the number k of
excesses (Section 18.3.3, Figure 18.14).

Author: Daniel Traian Pele
"""
import sys
from pathlib import Path

import numpy as np

OUTPUT = Path(__file__).resolve().parent
for _n in ("SFEclose", "SFEtailGPareto", "SFEhillquantile"):
    sys.path.insert(0, str(OUTPUT.parent / _n))
from SFEclose import losses, pyplot, save  # noqa: E402
from SFEhillquantile import hill, hill_quantile  # noqa: E402
from SFEtailGPareto import excesses, gpd_fit, pot  # noqa: E402


def main():
    plt = pyplot()
    x = losses()[1]
    n = len(x)
    K = np.arange(40, 1001, 10)
    P = []
    for k in K:
        u, y = excesses(x, k)
        g, b = gpd_fit(y)
        P.append((g, float(pot(.999, u, g, b, k / n)[0])))
    P = np.array(P)
    H = np.array([(1 / hill(x, k), hill_quantile(x, k, .999)) for k in K])
    s = -np.sort(-x)
    fig, ax = plt.subplots(1, 2, figsize=(5.8, 2.9), layout="constrained")
    w = 1.96 * (1 + P[:, 0]) / np.sqrt(K)
    ax[0].fill_between(K, P[:, 0] - w, P[:, 0] + w, color="#0057D9", alpha=.15, lw=0)
    for a, j in zip(ax, (0, 1)):
        a.plot(K, P[:, j], color="#0057D9", lw=1.2, label="POT")
        a.plot(K, H[:, j], "--", color="#E84A00", lw=1.2, label="Hill")
        a.set_xlabel("$k$")
    ax[0].axhline(0, color="#7A7A7A", lw=.6)
    ax[0].set_ylabel(r"$\hat{\gamma}$")
    ax[1].axhline(s[int(n * .001)], color="#7A7A7A", lw=.8, ls=":")
    ax[1].set_ylabel("99.9% VaR in %")
    ax[0].legend(frameon=False, fontsize=8)
    save(fig, OUTPUT / "SFEthreshold")
    f = K >= 100
    return {"pot": (float(P[f, 0].min()), float(P[f, 0].max())), "hill": (float(H[f, 0].min()), float(H[f, 0].max())), "potvar": (float(P[f, 1].min()), float(P[f, 1].max())),
            "hillvar": (float(H[f, 1].min()), float(H[f, 1].max())), "empirical": float(s[int(n * .001)])}


if __name__ == "__main__":
    print(main())
