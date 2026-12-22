"""Three paths of a standard Wiener process on [0, 1] with the band 0 +/- 2 sqrt(t).

Author: Daniel Traian Pele
"""
import csv
from pathlib import Path

import numpy as np

OUTPUT = Path(__file__).resolve().parent
N, PATHS, SEED, CHECK, CHECK_N = 1000, 3, 2026, 10000, 100
COLORS = ["#0057D9", "#E84A00", "#1A9E5C"]


def simulate(paths, n, rng):
    dW = rng.normal(0.0, np.sqrt(1.0 / n), (paths, n))
    return np.hstack([np.zeros((paths, 1)), dW.cumsum(axis=1)])


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    rng = np.random.default_rng(SEED)
    t = np.linspace(0.0, 1.0, N + 1)
    W = simulate(PATHS, N, rng)
    many = simulate(CHECK, CHECK_N, rng)                      # check Var(W_1) = 1 and Cov(W_1, W_0.5) = 0.5
    var1, cov = many[:, -1].var(), np.cov(many[:, -1], many[:, CHECK_N // 2])[0, 1]
    with (OUTPUT / "SFEWienerProcess.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["t"] + [f"path_{i + 1}" for i in range(PATHS)])
        writer.writerows(np.column_stack([t, W.T]).round(6).tolist())
    with (OUTPUT / "SFEWienerProcess_summary.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["paths_checked", "var_W1", "cov_W1_W05"])
        writer.writerow([CHECK, round(var1, 4), round(cov, 4)])
    fig, ax = plt.subplots(figsize=(5.5, 2.95), layout="constrained")
    ax.spines[["top", "right"]].set_visible(False)
    for i in range(PATHS):
        ax.plot(t, W[i], color=COLORS[i], lw=.9, label="Simulated paths" if i == 0 else None)
    ax.plot(t, 2 * np.sqrt(t), color="grey", ls="--", lw=.8, label=r"$\pm 2\sqrt{t}$")
    ax.plot(t, -2 * np.sqrt(t), color="grey", ls="--", lw=.8)
    ax.axhline(0, color="black", lw=.6)
    ax.set(xlabel=r"Time $t$", ylabel=r"$W_t$", xlim=(0, 1))
    fig.legend(loc="outside lower center", ncols=2, frameon=False, fontsize=8)
    fig.savefig(OUTPUT / "SFEWienerProcess.pdf", transparent=True, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(OUTPUT / "SFEWienerProcess.png", dpi=180, transparent=True)
    plt.close(fig)
    return {"var1": var1, "cov": cov, "paths": CHECK, "steps": N, "check_steps": CHECK_N}


if __name__ == "__main__":
    print(main())
