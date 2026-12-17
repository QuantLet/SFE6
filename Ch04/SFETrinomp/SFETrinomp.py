"""Five paths of a trinomial process with u = d = 1 and p = q = 0.25, with two-standard-deviation bands.

Author: Daniel Traian Pele
"""
import csv
from pathlib import Path

import numpy as np

OUTPUT = Path(__file__).resolve().parent
T, PATHS, SEED = 100, 5, 2026
P, Q, U, D = .25, .25, 1, 1
COLORS = ["#0057D9", "#E84A00", "#1A9E5C", "#7A4FBF", "#C9A100"]


def main():
    rng = np.random.default_rng(SEED)
    draws = rng.random((PATHS, T))
    steps = np.where(draws < P, U, np.where(draws < P + Q, -D, 0))
    paths = np.hstack([np.zeros((PATHS, 1), dtype=int), steps.cumsum(axis=1)])
    t = np.arange(T + 1)
    var_z = P * (1 - P) * U**2 + Q * (1 - Q) * D**2 + 2 * P * Q * U * D
    assert abs(var_z - (P * U**2 + Q * D**2 - (P * U - Q * D)**2)) < 1e-12
    mean, sd = t * (P * U - Q * D), np.sqrt(t * var_z)
    with (OUTPUT / "SFETrinomp.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["t", "mean", "lower", "upper"] + [f"path_{i + 1}" for i in range(PATHS)])
        writer.writerows(np.column_stack([t, mean, mean - 2 * sd, mean + 2 * sd, paths.T]).tolist())

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(5.5, 2.95), layout="constrained")
    ax.spines[["top", "right"]].set_visible(False)
    for i in range(PATHS):
        ax.plot(t, paths[i], color=COLORS[i], lw=1, label="Simulated paths" if i == 0 else None)
    ax.plot(t, mean, color="black", lw=1.4, label="Mean (zero)")
    ax.plot(t, mean + 2 * sd, color="grey", ls="--", lw=.8, label="Mean ± 2 standard deviations")
    ax.plot(t, mean - 2 * sd, color="grey", ls="--", lw=.8)
    ax.set(xlabel=r"Time $t$", ylabel=r"Process $X_t$", xlim=(0, T))
    fig.legend(loc="outside lower center", ncols=3, frameon=False, fontsize=8)
    fig.savefig(OUTPUT / "SFETrinomp.pdf", transparent=True, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(OUTPUT / "SFETrinomp.png", dpi=180, transparent=True)
    plt.close(fig)
    return {"var_z": var_z, "sd_t100": sd[-1]}


if __name__ == "__main__":
    print(main())
