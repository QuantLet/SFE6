"""Lagged Fibonacci generator U_i = U_{i-17} - U_{i-5} (mod 1), seeded by a linear congruential generator.

The 17 starting values come from N_i = (1366 N_{i-1} + 150889) mod 714025 with N_0 = 2026.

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

NPOINTS, SEED = 10000, 2026


def main():
    plt = plt_setup()
    U = list(lcg(1366, 150889, 714025, SEED, 17)[1:] / 714025)
    while len(U) < NPOINTS + 18:
        z = U[-17] - U[-5]
        U.append(z + 1 if z < 0 else z)
    U = np.array(U[17:])
    x, y = U[:-1], U[1:]
    write("SFEfibonacci", ["U_prev", "U"], zip(x.round(6), y.round(6)))
    fig, ax = plt.subplots(figsize=(3.4, 3.4), layout="constrained")
    ax.scatter(x[:NPOINTS], y[:NPOINTS], s=.6, color="#0057D9")
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel=r"$U_{i-1}$", ylabel=r"$U_i$", aspect="equal")
    save(fig, "SFEfibonacci")
    return {"mean": float(U.mean()), "var": float(U.var()), "corr": float(np.corrcoef(x, y)[0, 1])}


if __name__ == "__main__":
    print(main())
