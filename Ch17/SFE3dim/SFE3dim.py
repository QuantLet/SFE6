"""Scatterplots of the GARCH residuals of Merck, ThyssenKrupp and Volkswagen, 1997-2026, and of their ranks (Section 17.7.3, Figure 17.12).

Author: Daniel Traian Pele
"""
import sys
from pathlib import Path

import numpy as np

OUTPUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUTPUT.parent / "SFEstaticCop"))
from SFEstaticCop import ranks, residuals, returns, tau_matrix  # noqa: E402


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    names, label = ("MRK", "TKA", "VOW"), ("Merck", "ThyssenKrupp", "Volkswagen")
    _, X = returns(list(names), "1997-12-01")
    z = residuals(X)
    u = ranks(z)
    fig, ax = plt.subplots(3, 3, figsize=(5.4, 5.4), layout="constrained")
    for i in range(3):
        for j in range(3):
            a = ax[i, j]
            if i == j:
                a.text(.5, .5, label[i], ha="center", va="center", transform=a.transAxes)
                a.set(xticks=[], yticks=[])
                continue
            v = z if j > i else u
            a.plot(v[:, j], v[:, i], ".", ms=.9, color="#0057D9" if j > i else "#7A7A7A", rasterized=True)
            if j > i:
                a.set(xlim=(-6, 6), ylim=(-6, 6))
            a.tick_params(labelsize=7)
    for e in ("pdf", "png"):
        fig.savefig(OUTPUT / f"SFE3dim.{e}", dpi=200, transparent=True, metadata={"CreationDate": None, "ModDate": None} if e == "pdf" else {"Software": None})
    plt.close(fig)
    return {"n": len(z), "tau": tau_matrix(u).round(4).tolist(), "outside": int((np.abs(z) > 6).any(1).sum())}


if __name__ == "__main__":
    print(main())
