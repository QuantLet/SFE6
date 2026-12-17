"""RANDU, N_i = 65539 N_{i-1} mod 2^31: consecutive triples lie on 15 parallel planes.

Because 65539^2 = 6 * 65539 - 9 mod 2^31, every triple satisfies 9 U_{i-2} - 6 U_{i-1} + U_i = integer.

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

A, M, N0, STEPS = 65539, 2 ** 31, 1, 3000


def main():
    plt = plt_setup()
    U = lcg(A, 0, M, N0, STEPS)[1:] / M
    u2, u1, u0 = U[:-2], U[1:-1], U[2:]
    k = np.rint(9 * u2 - 6 * u1 + u0).astype(int)
    assert np.allclose(9 * u2 - 6 * u1 + u0, k, atol=1e-6)
    write("SFErandu", ["U_i-2", "U_i-1", "U_i", "plane"], zip(u2.round(6), u1.round(6), u0.round(6), k))
    fig = plt.figure(figsize=(5.5, 2.95), layout="constrained")
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    ax.scatter(u2, u1, u0, s=1.5, color="#0057D9", depthshade=False)
    ax.set(xlabel=r"$U_{i-2}$", ylabel=r"$U_{i-1}$", zlabel=r"$U_i$", xticks=[0, 1], yticks=[0, 1], zticks=[0, 1])
    ax.set_title("Generic view", fontsize=9)
    ax.view_init(elev=25, azim=-60)
    bx = fig.add_subplot(1, 2, 2, projection="3d")
    bx.scatter(u2, u1, u0, s=1.5, color="#0057D9", depthshade=False)
    bx.set(xticks=[], yticks=[], zticks=[0, 1], zlabel=r"$U_i$")
    bx.set_title("Edge-on view of the planes", fontsize=9)
    bx.view_init(elev=0, azim=np.degrees(np.arctan2(3, 2)), roll=0)
    bx.set_proj_type("ortho")
    save(fig, "SFErandu")
    return {"planes": len(set(k.tolist())), "kmin": int(k.min()), "kmax": int(k.max())}


if __name__ == "__main__":
    print(main())
