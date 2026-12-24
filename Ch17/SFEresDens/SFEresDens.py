"""Kernel density estimates of the GARCH residuals of ThyssenKrupp and Volkswagen, 1997-2007, and the normal density (Section 17.7.2, Figure 17.8).

Author: Daniel Traian Pele
"""
import sys
from pathlib import Path

import numpy as np
from scipy import stats

OUTPUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUTPUT.parent / "SFEstaticCop"))
from SFEstaticCop import PERIODS, residuals, returns  # noqa: E402


def kde(x, g):
    """Quartic kernel with the bandwidth of Silverman's rule."""
    h = 2.78 * x.std(ddof=1) * len(x) ** -.2
    v = (g[:, None] - x[None]) / h
    return (15 / 16 * (1 - v * v) ** 2 * (np.abs(v) <= 1)).mean(1) / h, h


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    _, X = returns(["TKA", "VOW"], *PERIODS["A"])
    z = residuals(X)
    g = np.linspace(-5, 5, 401)
    fig, ax = plt.subplots(1, 2, figsize=(5.8, 2.7), sharey=True, layout="constrained")
    out = {}
    for a, x, n in zip(ax, z.T, ("ThyssenKrupp", "Volkswagen")):
        f, h = kde(x, g)
        a.plot(g, f, color="#0057D9", lw=1.2, label="residuals")
        a.plot(g, stats.norm.pdf(g, x.mean(), x.std()), "--", color="#E84A00", lw=1.2, label="normal")
        a.set_title(n, fontsize=9)
        a.spines[["top", "right"]].set_visible(False)
        out[n] = {"h": float(h), "peak": float(f.max()), "below": int((x < -3).sum()), "expected": float(len(x) * stats.norm.cdf(-3)), "min": float(x.min()), "mass": float(f.sum() * (g[1] - g[0]))}
    ax[0].set_ylabel("density")
    ax[0].legend(frameon=False, fontsize=8, loc="upper left")
    for e in ("pdf", "png"):
        fig.savefig(OUTPUT / f"SFEresDens.{e}", dpi=200, transparent=True, metadata={"CreationDate": None, "ModDate": None} if e == "pdf" else {"Software": None})
    plt.close(fig)
    return out


if __name__ == "__main__":
    print(main())
