"""Densities of the Gumbel, Frechet and Weibull distributions (Section 18.3.1, Figure 18.6).

Author: Daniel Traian Pele
"""
import sys
from pathlib import Path

import numpy as np

OUTPUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUTPUT.parent / "SFEclose"))
from SFEclose import pyplot, save  # noqa: E402


def gumbel(x):
    return np.exp(-x - np.exp(-x))


def frechet(x, a):
    """Density of G_{1,a}, a > 0, x > 0."""
    return a * x ** (-a - 1) * np.exp(-x ** -a)


def weibull(x, a):
    """Density of G_{2,a}, a < 0, x < 0."""
    return -a * (-x) ** (-a - 1) * np.exp(-(-x) ** -a)


def main():
    plt = pyplot()
    x, p = np.linspace(-5, 5, 1001), np.linspace(.004, 5, 600)
    fig, ax = plt.subplots(figsize=(5.8, 3), layout="constrained")
    ax.plot(x, gumbel(x), color="#0057D9", label="Gumbel")
    ax.plot(p, frechet(p, 2), "--", color="#E84A00", label=r"Fréchet, $\alpha=2$")
    ax.plot(-p, weibull(-p, -2), "-.", color="#BA007C", label=r"Weibull, $\alpha=-2$")
    ax.set(xlabel="$x$", ylabel="density", ylim=(0, None))
    ax.legend(frameon=False, fontsize=8)
    save(fig, OUTPUT / "SFEevt1")
    z = np.linspace(1e-3, 2000, 4000001)
    return {"mass": (float(np.trapezoid(frechet(z, 2), z)), float(np.trapezoid(weibull(-z, -2), z)))}


if __name__ == "__main__":
    print(main())
