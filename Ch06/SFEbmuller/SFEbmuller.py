"""Box-Muller method: two independent standard normal variables from two uniforms.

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

N, SEED = 2000, 2026


def main():
    plt = plt_setup()
    rng = np.random.default_rng(SEED)
    U1, U2 = rng.uniform(size=N), rng.uniform(size=N)
    rho, theta = np.sqrt(-2 * np.log(U1)), 2 * np.pi * U2
    Z1, Z2 = rho * np.cos(theta), rho * np.sin(theta)
    write("SFEbmuller", ["U1", "U2", "Z1", "Z2"], zip(U1.round(6), U2.round(6), Z1.round(6), Z2.round(6)))
    fig, ax = plt.subplots(figsize=(3.4, 3.4), layout="constrained")
    ax.scatter(Z1, Z2, s=2, color="#0057D9")
    ax.set(xlim=(-4, 4), ylim=(-4, 4), xlabel=r"$Z_1$", ylabel=r"$Z_2$", aspect="equal")
    save(fig, "SFEbmuller")
    return {"mean1": float(Z1.mean()), "sd1": float(Z1.std(ddof=1)), "sd2": float(Z2.std(ddof=1)),
            "corr": float(np.corrcoef(Z1, Z2)[0, 1])}


if __name__ == "__main__":
    print(main())
