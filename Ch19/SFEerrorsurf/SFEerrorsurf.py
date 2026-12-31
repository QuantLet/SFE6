"""Error surface Q(w) of a single neuron for the OR function with threshold and logistic activation function (Section 19.1, Figure 19.4).

Inputs (0,0), (1,0), (0,1), (1,1), targets 0, 1, 1, 1, fixed bias w0 = -0.5, scale beta0 = 0.1 of the logistic function.

Author: Daniel Traian Pele
"""
import sys
from pathlib import Path

import numpy as np

OUTPUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUTPUT.parent / "SFEnnfit"))
from SFEnnfit import pyplot, save, write  # noqa: E402

X, Z, BIAS, SCALE = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], float), np.array([0., 1, 1, 1]), -.5, .1


def surface(w1, w2, threshold=False):
    u = np.stack([w1 * a + w2 * b + BIAS for a, b in X])
    y = (u > 0) * 1. if threshold else 1 / (1 + np.exp(-u / SCALE))
    return ((Z.reshape(-1, *[1] * (u.ndim - 1)) - y) ** 2).sum(axis=0)


def steps(ax, colours):
    """Draw the piecewise constant surface exactly: areas with constant Q and the walls between them, from back to front."""
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    areas = [(3, [(-1, -1), (.5, -1), (.5, 0), (0, .5), (-1, .5)]), (2, [(.5, 0), (1.5, -1), (.5, -1)]), (2, [(.5, .5), (0, .5), (.5, 0)]),
             (1, [(.5, 0), (.5, .5), (2, .5), (2, -1), (1.5, -1)]), (0, [(.5, .5), (2, .5), (2, 2), (.5, 2)])]
    walls = [(2, (.5, 0), (0, .5)), (2, (.5, -1), (.5, 0)), (1, (.5, 0), (.5, .5)), (1, (.5, 0), (1.5, -1)), (0, (.5, .5), (2, .5))]
    faces = [(z, [(*p, z) for p in P], sum(map(sum, P)) / len(P)) for z, P in areas] + [(z + .5, [(*p, z), (*q, z), (*q, z + 1), (*p, z + 1)], (sum(p) + sum(q)) / 2) for z, p, q in walls]
    faces += [(z, [(y, x, u) for x, y, u in P], s) for z, P, s in faces]                                    # Q is symmetric in w_1 and w_2
    for k, (z, P, s) in enumerate(sorted(faces, key=lambda f: f[2])):
        c = Poly3DCollection([P], facecolor=colours(z / 3), edgecolor=colours(z / 3), linewidth=.3)
        c.set_sort_zpos(0)
        c.set_zorder(10 + k)
        ax.add_collection3d(c)
    ax.computed_zorder = False
    ax.set(xlim=(-1, 2), ylim=(-1, 2))


def main():
    plt = pyplot()
    g = np.linspace(-1, 2, 241)
    a, b = np.meshgrid(g, g)
    fig = plt.figure(figsize=(6.2, 3))
    out = {}
    for i, th in enumerate((True, False)):
        q = surface(a, b, th)
        ax = fig.add_subplot(1, 2, i + 1, projection="3d")
        if th:
            steps(ax, plt.cm.viridis)
        else:
            ax.plot_surface(a, b, q, cmap="viridis", rcount=241, ccount=241, linewidth=0, antialiased=False, rasterized=True)
        ax.set(xlabel="$w_1$", ylabel="$w_2$", zlim=(0, 3.1))
        ax.set_title("threshold function" if th else "logistic function", fontsize=9)
        ax.view_init(28, 50)
        ax.tick_params(labelsize=7, pad=-1)
        out["threshold" if th else "logistic"] = {"values": sorted({round(float(v), 3) for v in q.ravel()})[:6] if th else None, "min": float(q.min()), "max": float(q.max())}
    fig.subplots_adjust(left=0, right=.95, bottom=.08, top=.9, wspace=.08)
    save(fig, OUTPUT / "SFEerrorsurf")
    write(OUTPUT / "SFEerrorsurf.csv", ["w1", "w2", "threshold", "logistic"], [(float(x), float(y), float(surface(x, y, True)), float(surface(x, y))) for x in g[::20] for y in g[::20]])
    return out


if __name__ == "__main__":
    for k, v in main().items():
        print(k, v)
