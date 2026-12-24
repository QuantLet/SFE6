"""Contours of densities with N(0,1) and t(3) margins and four copulae with Kendall's tau 1/3 (Section 17.1, Figure 17.1).

Author: Daniel Traian Pele
"""
import sys
from pathlib import Path

import numpy as np
from scipy import stats

OUTPUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUTPUT.parent / "SFEstaticCop"))
from SFEstaticCop import dependence, loglik  # noqa: E402


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    par = {"Gaussian": (.5,), "Clayton": (1.,), "Frank": (3.3058,), "Gumbel": (1.5,)}
    x = np.linspace(-3.2, 3.2, 241)
    U = np.stack(np.meshgrid(stats.norm.cdf(x), stats.t.cdf(x, 3), indexing="ij"), -1)
    base = stats.norm.pdf(x)[:, None] * stats.t.pdf(x, 3)[None]
    fig, ax = plt.subplots(2, 2, figsize=(5.2, 5), sharex=True, sharey=True, layout="constrained")
    out = {}
    for a, (f, p) in zip(ax.flat, par.items()):
        if f == "Frank":
            t, g = p[0], np.exp(-p[0] * U)
            c = t * (1 - np.exp(-t)) * g.prod(-1) / (1 - np.exp(-t) - (1 - g).prod(-1)) ** 2
            s = np.linspace(0, t, 20001)[1:]
            out[f] = 1 - 4 / t * (1 - np.mean(s / np.expm1(s)))
        else:
            c = np.exp(loglik(f, U, p))
            out[f] = float(dependence(f, p)[0])
        h = a.contour(x, x, (c * base).T, levels=[.005, .02, .05, .1, .15, .2], colors="#0057D9", linewidths=1)
        a.clabel(h, levels=[.02, .1], fontsize=7)
        a.set_title(f, fontsize=9)
        a.set_aspect("equal")
        a.spines[["top", "right"]].set_visible(False)
    fig.supxlabel("$x_1$", fontsize=9)
    fig.supylabel("$x_2$", fontsize=9)
    for e in ("pdf", "png"):
        fig.savefig(OUTPUT / f"SFEplotCop.{e}", dpi=200, transparent=True, metadata={"CreationDate": None, "ModDate": None} if e == "pdf" else {"Software": None})
    plt.close(fig)
    return out


if __name__ == "__main__":
    print(main())
