"""Linear congruential generator N_i = 1229 N_{i-1} mod 2048: all pairs lie on a few parallel lines.

Author: Daniel Traian Pele
"""
import csv
from pathlib import Path

import numpy as np

OUTPUT = Path(__file__).resolve().parent


def save(fig, name):
    import matplotlib.pyplot as plt
    fig.savefig(OUTPUT / (name + ".pdf"), transparent=True, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(OUTPUT / (name + ".png"), dpi=180, transparent=True)
    plt.close(fig)


def plt_setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    return plt


def write(name, header, rows):
    with (OUTPUT / (name + ".csv")).open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(header)
        writer.writerows(rows)


def lcg(a, b, M, n0, n):
    N = [n0]
    for _ in range(n):
        N.append((a * N[-1] + b) % M)
    return np.array(N, dtype=float)

NAME, A, B, M, N0, STEPS = "SFErangen2", 1229, 0, 2048, 1, 2048
Z0, Z1 = -1, 5


def main():
    plt = plt_setup()
    N = lcg(A, B, M, N0, STEPS)
    U = N / M
    x, y = U[:-1], U[1:]
    c = np.rint(Z0 * x + Z1 * y - Z1 * B / M).astype(int)          # the line through each point
    write(NAME, ["U_prev", "U", "line_c"], zip(x.round(6), y.round(6), c))
    fig, ax = plt.subplots(figsize=(3.4, 3.4), layout="constrained")
    grid = np.linspace(0, 1, 201)
    for k, line in enumerate(sorted(set(c))):
        ax.plot(grid, (line + Z1 * B / M - Z0 * grid) / Z1, color="#0057D9", lw=.7, alpha=.6,
                label=LABEL if k == 0 else None)
    ax.scatter(x, y, s=10, color="#E84A00", zorder=3, label=r"$(U_{i-1},U_i)$")
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel=r"$U_{i-1}$", ylabel=r"$U_i$", aspect="equal")
    fig.legend(loc="outside lower center", ncols=2, frameon=False, fontsize=8)
    save(fig, NAME)
    return {"lines": sorted(set(c.tolist())), "distinct": len(set(N.tolist())), "period": period(N)}


def coef(z, first=False):
    s = "" if z == 1 else "-" if z == -1 else f"{z:d}"
    return s if first or z < 0 else "+" + s


LABEL = rf"Lines ${coef(Z0, True)}U_{{i-1}}{coef(Z1)}U_i=c$"


def period(N):
    first = {}
    for i, v in enumerate(N):
        if v in first:
            return i - first[v]
        first[v] = i
    return None


if __name__ == "__main__":
    print(main())
