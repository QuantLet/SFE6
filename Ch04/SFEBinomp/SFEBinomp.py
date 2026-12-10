"""Three paths of an ordinary random walk for p = 0.5, 0.4 and 0.6 with two-standard-deviation bands.

Author: Daniel Traian Pele
"""
import csv
from pathlib import Path

import numpy as np

OUTPUT = Path(__file__).resolve().parent
T, PATHS, SEED = 100, 3, 2026
CASES = {1: .5, 2: .4, 3: .6}              # figure number : probability of an up move
COLORS = ["#0057D9", "#E84A00", "#1A9E5C"]


def simulate(p, rng):
    steps = np.where(rng.random((PATHS, T)) < p, 1, -1)
    return np.hstack([np.zeros((PATHS, 1), dtype=int), steps.cumsum(axis=1)])


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    rng = np.random.default_rng(SEED)
    t = np.arange(T + 1)
    summary = []
    for number, p in CASES.items():
        paths = simulate(p, rng)
        mean, sd = t * (2 * p - 1), np.sqrt(t * 4 * p * (1 - p))     # E[X_t] and sd(X_t) for X_0 = 0
        inside = np.mean(np.abs(paths - mean) <= 2 * sd)
        summary.append([p, mean[-1], sd[-1], inside])
        with (OUTPUT / f"SFEBinomp_{number}.csv").open("w", newline="") as out:
            writer = csv.writer(out)
            writer.writerow(["t", "mean", "lower", "upper"] + [f"path_{i + 1}" for i in range(PATHS)])
            writer.writerows(np.column_stack([t, mean, mean - 2 * sd, mean + 2 * sd, paths.T]).tolist())
        fig, ax = plt.subplots(figsize=(5.5, 2.95), layout="constrained")
        ax.spines[["top", "right"]].set_visible(False)
        for i in range(PATHS):
            ax.plot(t, paths[i], color=COLORS[i], lw=1, label="Simulated paths" if i == 0 else None)
        ax.plot(t, mean, color="black", lw=1.4, label=rf"Mean $t(2p-1)$, $p={p}$")
        ax.plot(t, mean + 2 * sd, color="grey", ls="--", lw=.8, label="Mean ± 2 standard deviations")
        ax.plot(t, mean - 2 * sd, color="grey", ls="--", lw=.8)
        ax.set(xlabel=r"Time $t$", ylabel=r"Process $X_t$", xlim=(0, T))
        fig.legend(loc="outside lower center", ncols=3, frameon=False, fontsize=8)
        fig.savefig(OUTPUT / f"SFEBinomp_{number}.pdf", transparent=True, metadata={"CreationDate": None, "ModDate": None})
        fig.savefig(OUTPUT / f"SFEBinomp_{number}.png", dpi=180, transparent=True)
        plt.close(fig)
    with (OUTPUT / "SFEBinomp_summary.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["p", "mean_t100", "sd_t100", "share_inside_band"])
        writer.writerows(summary)
    return {"summary": summary}


if __name__ == "__main__":
    print(main())
