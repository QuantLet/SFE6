"""PP plots of pseudo random numbers with extreme value distributions (Section 18.3.1, Figure 18.7).

Author: Daniel Traian Pele
"""
import sys
from pathlib import Path

import numpy as np
from scipy import stats

OUTPUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUTPUT.parent / "SFEclose"))
from SFEclose import pyplot, save  # noqa: E402


def main():
    plt = pyplot()
    n = 500
    u = np.random.default_rng(2026).random((4, n))
    e = -np.log(u)
    p = (np.arange(1, n + 1) - .5) / n
    fig, ax = plt.subplots(2, 2, figsize=(5.2, 5), sharex=True, sharey=True, layout="constrained")
    out = {}
    for a, x, t in zip(ax.ravel(), (e[0] ** -.5, -e[1] ** .5, -np.log(e[2]), -np.log(e[3])), ("Fréchet and normal", "Weibull and normal", "Gumbel and normal", "Gumbel and Gumbel")):
        x = np.sort(x)
        f = np.exp(-np.exp(-x)) if t == "Gumbel and Gumbel" else stats.norm.cdf((x - x.mean()) / x.std(ddof=1))
        a.plot(p, f, ".", ms=3, color="#0057D9")
        a.plot([0, 1], [0, 1], color="#E84A00", lw=1)
        a.set_title(t, fontsize=9)
        a.set(xlim=(0, 1), ylim=(0, 1))
        out[t] = float(abs(p - f).max())
    fig.supxlabel("empirical probability", fontsize=9)
    fig.supylabel("probability under the hypothetical distribution", fontsize=9)
    save(fig, OUTPUT / "SFEevt2")
    return out


if __name__ == "__main__":
    print(main())
