"""GARCH(1,1) process with alpha = 0.15, beta = 0.80 and unit unconditional variance, n = 1000 (Section 13.1, Figure 13.2).

The innovations are those of SFEtimewn. The recursion starts at the unconditional variance.

Author: Daniel Traian Pele
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUTPUT = Path(__file__).resolve().parent
N, SEED, ALPHA, BETA = 1000, 2026, .15, .80
OMEGA = 1 - ALPHA - BETA


def main():
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    z = np.random.default_rng(SEED).standard_normal(N)
    s2, e = np.empty(N), np.empty(N)
    s2[0] = 1.
    e[0] = z[0]
    for t in range(1, N):
        s2[t] = OMEGA + ALPHA * e[t - 1] ** 2 + BETA * s2[t - 1]
        e[t] = np.sqrt(s2[t]) * z[t]
    np.savetxt(OUTPUT / "SFEtimegarch.csv", np.column_stack([np.arange(1, N + 1), e, np.sqrt(s2)]), delimiter=",",
               header="t,epsilon,sigma", comments="", fmt=["%d", "%.8f", "%.8f"])
    fig, ax = plt.subplots(figsize=(5.5, 2.1), layout="constrained")
    ax.spines[["top", "right"]].set_visible(False)
    t = np.arange(1, N + 1)
    ax.plot(t, e, color="#0057D9", lw=.6)
    for sign in (-2, 2):
        ax.plot(t, sign * np.sqrt(s2), color="#E84A00", lw=.7)
    ax.set(xlabel="$t$", ylabel=r"$\varepsilon_t$ and $\pm 2\sigma_t$", xlim=(0, N), ylim=(-7, 7))
    fig.savefig(OUTPUT / "SFEtimegarch.pdf", transparent=True, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(OUTPUT / "SFEtimegarch.png", dpi=180, transparent=True)
    plt.close(fig)
    return {"e": e, "s2": s2, "kurt": float(np.mean((e - e.mean()) ** 4) / e.var() ** 2)}


if __name__ == "__main__":
    r = main()
    print("kurtosis", r["kurt"], "max |eps|", abs(r["e"]).max(), "sigma range", np.sqrt(r["s2"].min()), np.sqrt(r["s2"].max()))
