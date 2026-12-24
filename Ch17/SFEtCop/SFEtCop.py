"""Density and distribution function of the t copula with psi = 0.2 and 3 degrees of freedom (Section 17.2.2, Figure 17.4).

Author: Daniel Traian Pele
"""
import sys
from pathlib import Path

import numpy as np

OUTPUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUTPUT.parent / "SFEstaticCop"))
from SFEstaticCop import cdf, loglik  # noqa: E402


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    p = (.2, 3)
    g = (np.arange(200) + .5) / 200
    U = np.stack(np.meshgrid(g, g, indexing="ij"), -1)
    c = np.exp(loglik("t", U, p))
    C = cdf("t", U.reshape(-1, 2), p).reshape(200, 200)
    fig = plt.figure(figsize=(5.6, 5.2), layout="constrained")
    for i, (z, lev, top) in enumerate(((c, [.25, .5, .75, 1, 1.5, 2, 4], 5), (C, np.arange(.1, .95, .1), 1))):
        a = fig.add_subplot(2, 2, 2 * i + 1, projection="3d")
        a.plot_surface(U[..., 0], U[..., 1], np.minimum(z, top), color="#0057D9", alpha=.75, rcount=30, ccount=30, linewidth=.2, edgecolor="white")
        a.view_init(25, -125)
        a.set(xlabel="$u_1$", ylabel="$u_2$", xticks=[0, .5, 1], yticks=[0, .5, 1], zlim=(0, top))
        a.tick_params(labelsize=7, pad=-1)
        b = fig.add_subplot(2, 2, 2 * i + 2)
        b.clabel(b.contour(g, g, z.T, levels=lev, colors="#0057D9", linewidths=1), fontsize=6.5)
        b.set_title(("density", "distribution function")[i], fontsize=9)
        b.set(aspect="equal", xlabel="$u_1$", ylabel="$u_2$")
    for e in ("pdf", "png"):
        fig.savefig(OUTPUT / f"SFEtCop.{e}", dpi=200, transparent=True, metadata={"CreationDate": None, "ModDate": None} if e == "pdf" else {"Software": None})
    plt.close(fig)
    return {"mass": float(c.mean()), "corner": [float(c[0, 0]), float(c[0, -1])], "C": float(C[99:101, 99:101].mean())}


if __name__ == "__main__":
    print(main())
