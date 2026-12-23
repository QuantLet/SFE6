"""Gaussian white noise, n = 1000 (Section 13.1, Figure 13.1).

The same innovations drive the GARCH(1,1) path of SFEtimegarch, so that the two figures differ only in the volatility.

Author: Daniel Traian Pele
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUTPUT = Path(__file__).resolve().parent
N, SEED = 1000, 2026


def main():
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    z = np.random.default_rng(SEED).standard_normal(N)
    np.savetxt(OUTPUT / "SFEtimewn.csv", np.column_stack([np.arange(1, N + 1), z]), delimiter=",", header="t,Z", comments="", fmt=["%d", "%.8f"])
    fig, ax = plt.subplots(figsize=(5.5, 2.1), layout="constrained")
    ax.spines[["top", "right"]].set_visible(False)
    ax.plot(np.arange(1, N + 1), z, color="#0057D9", lw=.6)
    ax.set(xlabel="$t$", ylabel="$Z_t$", xlim=(0, N), ylim=(-7, 7))
    fig.savefig(OUTPUT / "SFEtimewn.pdf", transparent=True, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(OUTPUT / "SFEtimewn.png", dpi=180, transparent=True)
    plt.close(fig)
    return {"z": z, "kurt": float(np.mean((z - z.mean()) ** 4) / z.var() ** 2)}


if __name__ == "__main__":
    print("kurtosis", main()["kurt"])
