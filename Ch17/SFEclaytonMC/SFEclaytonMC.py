"""Monte Carlo sample of the Clayton copula with theta = 0.79, uniform and standard normal margins (Section 17.4.1, Figure 17.6).

Author: Daniel Traian Pele
"""
import sys
from pathlib import Path

import numpy as np
from scipy import special

OUTPUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUTPUT.parent / "SFEstaticCop"))
from SFEstaticCop import simulate, tau_matrix  # noqa: E402


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    u = simulate("Clayton", (.79,), 10000, np.random.default_rng(2026))
    x = special.ndtri(u)
    fig, ax = plt.subplots(1, 2, figsize=(5.8, 3), layout="constrained")
    for a, z, l in zip(ax, (u, x), ("u", "x")):
        a.plot(z[:, 0], z[:, 1], ".", ms=1.1, color="#0057D9", rasterized=True)
        a.set(xlabel=f"${l}_1$", ylabel=f"${l}_2$", aspect="equal")
        a.spines[["top", "right"]].set_visible(False)
    ax[1].set(xlim=(-4, 4), ylim=(-4, 4))
    for e in ("pdf", "png"):
        fig.savefig(OUTPUT / f"SFEclaytonMC.{e}", dpi=200, transparent=True, metadata={"CreationDate": None, "ModDate": None} if e == "pdf" else {"Software": None})
    plt.close(fig)
    return {"tau": float(tau_matrix(u)[0, 1]), "theory": .79 / 2.79, "lower": int((u.max(1) < .01).sum()), "upper": int((u.min(1) > .99).sum())}


if __name__ == "__main__":
    print(main())
