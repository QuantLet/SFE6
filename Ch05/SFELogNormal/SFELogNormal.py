"""Densities of the standard normal N(0, 1) and of the lognormal law of exp(Z), Z ~ N(0, 1).

Author: Daniel Traian Pele
"""
import csv
from pathlib import Path

import numpy as np

OUTPUT = Path(__file__).resolve().parent


def normal_pdf(x):
    return np.exp(-x ** 2 / 2) / np.sqrt(2 * np.pi)


def lognormal_pdf(x):
    out = np.zeros_like(x)
    pos = x > 0
    out[pos] = normal_pdf(np.log(x[pos])) / x[pos]           # the factor 1/x comes from the change of variable
    return out


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    x = np.linspace(-4, 8, 2401)
    f, g = normal_pdf(x), lognormal_pdf(x)
    mode = np.exp(-1.0)
    with (OUTPUT / "SFELogNormal.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["x", "normal", "lognormal"])
        writer.writerows(np.column_stack([x, f, g]).round(6).tolist())
    with (OUTPUT / "SFELogNormal_summary.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["lognormal_mode", "lognormal_max_density", "lognormal_median", "lognormal_mean"])
        writer.writerow([round(mode, 4), round(float(lognormal_pdf(np.array([mode]))[0]), 4), 1, round(np.exp(.5), 4)])
    fig, ax = plt.subplots(figsize=(5.5, 2.95), layout="constrained")
    ax.spines[["top", "right"]].set_visible(False)
    ax.plot(x, f, color="#0057D9", lw=1.2, label=r"Normal $N(0,1)$")
    ax.plot(x, g, color="#E84A00", lw=1.2, ls="--", label=r"Lognormal: density of $e^{Z}$, $Z\sim N(0,1)$")
    ax.set(xlabel=r"$x$", ylabel="Density", xlim=(-4, 8), ylim=(0, None))
    fig.legend(loc="outside lower center", ncols=2, frameon=False, fontsize=8)
    fig.savefig(OUTPUT / "SFELogNormal.pdf", transparent=True, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(OUTPUT / "SFELogNormal.png", dpi=180, transparent=True)
    plt.close(fig)
    return {"mode": mode, "max": float(lognormal_pdf(np.array([mode]))[0]), "mean": np.exp(.5)}


if __name__ == "__main__":
    print(main())
