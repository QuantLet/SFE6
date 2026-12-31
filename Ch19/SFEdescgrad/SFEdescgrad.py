"""Paths of gradient descent, stochastic gradient descent and Adam on the error surface of a single neuron (Section 19.2, Figure 19.9).

Author: Daniel Traian Pele
"""
import sys
from pathlib import Path

import numpy as np

OUTPUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUTPUT.parent / "SFEnnfit"))
sys.path.insert(0, str(OUTPUT.parent / "SFEerrorsurf"))
from SFEerrorsurf import BIAS, SCALE, X, Z, surface  # noqa: E402
from SFEnnfit import BLUE, PURPLE, RED, pyplot, save, write  # noqa: E402

START, SCALE_PATH = np.array([-.35, .15]), .3


def gradient(w, j):
    u = X[j] @ w + BIAS
    y = 1 / (1 + np.exp(-u / SCALE_PATH))
    return (-2 * (Z[j] - y) * y * (1 - y) / SCALE_PATH) @ X[j]


def main():
    import SFEerrorsurf
    plt, rng, every = pyplot(), np.random.default_rng(2026), np.arange(4)
    paths = {}
    w = [START]
    for _ in range(60):
        w.append(w[-1] - .05 * gradient(w[-1], every))
    paths["gradient descent"] = np.array(w)
    w = [START]
    for k in range(15):                                             # 15 passes through the training set, T = 4 steps each
        for j in rng.permutation(4):
            w.append(w[-1] - .2 / (1 + .05 * k) * gradient(w[-1], np.array([j])))
    paths["stochastic gradient descent"] = np.array(w)
    w, m, v = [START], np.zeros(2), np.zeros(2)
    for k in range(1, 61):
        g = gradient(w[-1], every)
        m, v = .9 * m + .1 * g, .999 * v + .001 * g * g
        w.append(w[-1] - .08 * (m / (1 - .9 ** k)) / (np.sqrt(v / (1 - .999 ** k)) + 1e-8))
    paths["Adam"] = np.array(w)
    SFEerrorsurf.SCALE = SCALE_PATH
    a = np.linspace(-1, 2, 121)
    q = surface(*np.meshgrid(a, a))
    fig, ax = plt.subplots(figsize=(4.6, 3.3), layout="constrained")
    c = ax.contourf(a, a, q, levels=15, cmap="Greys_r", alpha=.55)
    fig.colorbar(c, ax=ax, label="$Q(w)$")
    for (k, p), col, s in zip(paths.items(), (BLUE, RED, PURPLE), ("o-", ".-", "^-")):
        ax.plot(p[:, 0], p[:, 1], s, color=col, ms=3, lw=1, label=k)
    ax.set(xlabel="$w_1$", ylabel="$w_2$", xlim=(-1, 2), ylim=(-1, 2))
    ax.legend(frameon=True, fontsize=8, loc="lower left")
    save(fig, OUTPUT / "SFEdescgrad")
    write(OUTPUT / "SFEdescgrad.csv", ["method", "step", "w1", "w2", "Q"], [(k, i, float(p[i, 0]), float(p[i, 1]), float(surface(*p[i]))) for k, p in paths.items() for i in range(0, 61, 10)])
    out = {k: [float(surface(*p[i])) for i in (0, 20, 60)] for k, p in paths.items()}
    SFEerrorsurf.SCALE = SCALE
    return out


if __name__ == "__main__":
    for k, v in main().items():
        print(k, v)
