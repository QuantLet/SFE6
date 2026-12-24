"""Monte Carlo sample of a three-dimensional t copula with 3 degrees of freedom, uniform and t(3) margins (Section 17.4.1, Figure 17.7).

Author: Daniel Traian Pele
"""
from pathlib import Path

import numpy as np
from scipy import stats

OUTPUT = Path(__file__).resolve().parent


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    n, nu, rng = 5000, 3, np.random.default_rng(2026)
    L = np.linalg.cholesky(np.full((3, 3), .5) + .5 * np.eye(3))
    x = rng.standard_normal((n, 3)) @ L.T / np.sqrt(rng.chisquare(nu, n) / nu)[:, None]
    u = stats.t.cdf(x, nu)
    fig, ax = plt.subplots(2, 3, figsize=(5.8, 4), layout="constrained")
    for j, (a, b) in enumerate(((0, 1), (0, 2), (1, 2))):
        for i, (z, l) in enumerate(((u, "u"), (x, "x"))):
            ax[i, j].plot(z[:, a], z[:, b], ".", ms=1.1, color="#0057D9", rasterized=True)
            ax[i, j].set(xlabel=f"${l}_{a + 1}$", ylabel=f"${l}_{b + 1}$", aspect="equal")
            ax[i, j].spines[["top", "right"]].set_visible(False)
            if i:
                ax[i, j].set(xlim=(-15, 15), ylim=(-15, 15))
    for e in ("pdf", "png"):
        fig.savefig(OUTPUT / f"SFEtMC.{e}", dpi=200, transparent=True, metadata={"CreationDate": None, "ModDate": None} if e == "pdf" else {"Software": None})
    plt.close(fig)
    return {"outside": int((np.abs(x) > 15).any(1).sum()), "tau": float(stats.kendalltau(u[:, 0], u[:, 1]).statistic), "corners": float(((u[:, 0] < .05) & (u[:, 1] > .95)).mean())}


if __name__ == "__main__":
    print(main())
