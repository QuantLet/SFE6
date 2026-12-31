"""Activation functions and their derivatives: logistic function, tanh, ReLU and GELU (Section 19.1, Figure 19.7).

Author: Daniel Traian Pele
"""
import sys
from pathlib import Path

import numpy as np

OUTPUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUTPUT.parent / "SFEnnfit"))
from scipy.stats import norm  # noqa: E402

from SFEnnfit import BLUE, GREY, PURPLE, RED, pyplot, save, write  # noqa: E402


def main():
    plt = pyplot()
    u = np.linspace(-4, 4, 401)
    s = 1 / (1 + np.exp(-u))
    f = {"logistic": (s, s * (1 - s)), "tanh": (np.tanh(u), 1 - np.tanh(u) ** 2), "ReLU": (np.maximum(u, 0), (u > 0) * 1.), "GELU": (u * norm.cdf(u), norm.cdf(u) + u * norm.pdf(u))}
    fig, ax = plt.subplots(1, 2, figsize=(6.2, 2.4), layout="constrained")
    for (k, v), c, l in zip(f.items(), (BLUE, RED, GREY, PURPLE), ("-", "--", "-.", ":")):
        ax[0].plot(u, v[0], l, color=c, label=k)
        ax[1].plot(u, v[1], l, color=c)
    ax[0].set(xlabel="$u$", ylabel=r"$\psi(u)$", ylim=(-1.2, 3))
    ax[1].set(xlabel="$u$", ylabel=r"$\psi'(u)$")
    ax[0].legend(frameon=False, fontsize=8)
    save(fig, OUTPUT / "SFEactivation")
    write(OUTPUT / "SFEactivation.csv", ["u"] + [a + b for a in f for b in ("", "_derivative")], [[float(u[i])] + [float(v[j][i]) for v in f.values() for j in (0, 1)] for i in range(0, 401, 25)])
    return {k: float(v[1].max()) for k, v in f.items()}


if __name__ == "__main__":
    for k, v in main().items():
        print(k, v)
