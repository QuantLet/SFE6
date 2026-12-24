"""Frechet-Hoeffding upper bound, product copula and lower bound (Section 17.2.1, Figure 17.2).

Author: Daniel Traian Pele
"""
from pathlib import Path

import numpy as np

OUTPUT = Path(__file__).resolve().parent


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    u = np.linspace(0, 1, 101)
    X, Y = np.meshgrid(u, u)
    fig = plt.figure(figsize=(5.4, 6.4), layout="constrained")
    for i, (n, C) in enumerate((("$M$", np.minimum(X, Y)), (r"$\Pi$", X * Y), ("$W$", np.maximum(X + Y - 1, 0)))):
        a = fig.add_subplot(3, 2, 2 * i + 1, projection="3d")
        a.plot_surface(X, Y, C, color="#0057D9", alpha=.75, rcount=20, ccount=20, linewidth=.2, edgecolor="white")
        a.view_init(25, -125)
        a.set(xlabel="$u_1$", ylabel="$u_2$", xticks=[0, .5, 1], yticks=[0, .5, 1], zticks=[0, .5, 1])
        a.tick_params(labelsize=7, pad=-1)
        b = fig.add_subplot(3, 2, 2 * i + 2)
        h = b.contour(X, Y, C, levels=np.arange(.1, .95, .1), colors="#0057D9", linewidths=1)
        b.clabel(h, fontsize=6.5)
        b.set_title(n, fontsize=10)
        b.set(aspect="equal", xlabel="$u_1$", ylabel="$u_2$")
    for e in ("pdf", "png"):
        fig.savefig(OUTPUT / f"SFEfrechet.{e}", dpi=200, transparent=True, metadata={"CreationDate": None, "ModDate": None} if e == "pdf" else {"Software": None})
    plt.close(fig)
    return bool((np.maximum(X + Y - 1, 0) <= X * Y + 1e-12).all() and (X * Y <= np.minimum(X, Y) + 1e-12).all())


if __name__ == "__main__":
    print(main())
