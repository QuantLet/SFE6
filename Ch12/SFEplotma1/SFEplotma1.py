"""Two realisations of the MA(1) process X_t = 0.5 e_{t-1} + e_t, n = 10 and n = 20 (Section 12.8, Figure 12.7).

e_t i.i.d. N(0,1), seed 2026; e_0 is drawn as well, so that the paths are stationary. SFElikma1 uses the same paths.

Author: Daniel Traian Pele
"""
import csv
from pathlib import Path

import numpy as np

OUTPUT = Path(__file__).resolve().parent
BETA, SIZES, SEED = .5, (10, 20), 2026


def paths():
    rng = np.random.default_rng(SEED)
    out = {}
    for n in SIZES:
        e = rng.standard_normal(n + 1)
        out[n] = BETA * e[:-1] + e[1:]
    return out


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    x = paths()
    fig, axes = plt.subplots(2, 1, figsize=(5.5, 3.4), sharey=True, layout="constrained")
    for ax, n in zip(axes, SIZES):
        ax.spines[["top", "right"]].set_visible(False)
        ax.axhline(0, color="black", lw=.5)
        ax.plot(range(1, n + 1), x[n], "o-", color="#0057D9", lw=1, ms=3)
        ax.set_title(f"$n={n}$", fontsize=9)
        ax.set_ylabel("$X_t$")
        ax.set_xticks(range(1, n + 1, 1 if n == 10 else 2))
    axes[-1].set_xlabel("$t$")
    fig.savefig(OUTPUT / "SFEplotma1.pdf", transparent=True, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(OUTPUT / "SFEplotma1.png", dpi=180, transparent=True)
    plt.close(fig)
    with (OUTPUT / "SFEplotma1.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["n", "t", "x"])
        w.writerows([n, t, round(float(v), 8)] for n in SIZES for t, v in enumerate(x[n], 1))
    return x


if __name__ == "__main__":
    print(main())
