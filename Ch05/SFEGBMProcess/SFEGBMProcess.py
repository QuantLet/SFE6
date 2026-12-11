"""A path of geometric Brownian motion dS = mu S dt + sigma S dW with its mean and median.

Author: Daniel Traian Pele
"""
import csv
from pathlib import Path

import numpy as np

OUTPUT = Path(__file__).resolve().parent
MU, SIGMA, S0, N, SEED = .05, .2, 1., 1000, 2026


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    rng = np.random.default_rng(SEED)
    t = np.linspace(0, 1, N + 1)
    W = np.concatenate([[0], rng.normal(0, np.sqrt(1 / N), N).cumsum()])
    S = S0 * np.exp((MU - SIGMA ** 2 / 2) * t + SIGMA * W)     # exact solution, see the example in the section on Ito's lemma
    with (OUTPUT / "SFEGBMProcess.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["t", "S"])
        writer.writerows(np.column_stack([t, S]).round(6).tolist())
    fig, ax = plt.subplots(figsize=(5.5, 2.95), layout="constrained")
    ax.spines[["top", "right"]].set_visible(False)
    ax.plot(t, S, color="#0057D9", lw=.9, label=rf"Path, $\mu={MU:g}$, $\sigma={SIGMA:g}$, $S_0={S0:g}$")
    ax.plot(t, S0 * np.exp(MU * t), color="black", lw=1.2, label=r"Mean $S_0e^{\mu t}$")
    ax.plot(t, S0 * np.exp((MU - SIGMA ** 2 / 2) * t), color="#E84A00", ls="--", lw=1.1,
            label=r"Median $S_0e^{(\mu-\sigma^2/2)t}$")
    ax.set(xlabel=r"Time $t$", ylabel=r"$S_t$", xlim=(0, 1))
    fig.legend(loc="outside lower center", ncols=3, frameon=False, fontsize=8)
    fig.savefig(OUTPUT / "SFEGBMProcess.pdf", transparent=True, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(OUTPUT / "SFEGBMProcess.png", dpi=180, transparent=True)
    plt.close(fig)
    return {"S1": S[-1]}


if __name__ == "__main__":
    print(main())
