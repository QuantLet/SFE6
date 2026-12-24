"""Kernel density of the daily DAX returns and of a normal distribution (Section 15.5, Figure 15.3).

Simple returns, December 2016 to November 2026, quartic kernel. The normal density with the same mean and variance is smoothed with
the same kernel and bandwidth, so that both curves have the same smoothing bias.

Author: Daniel Traian Pele
"""
import csv
from pathlib import Path

import numpy as np

OUTPUT = Path(__file__).resolve().parent


def load():
    data = {}
    with (OUTPUT / "observations.csv").open() as f:
        for r in csv.DictReader(f):
            data.setdefault(r["series"], ([], []))
            data[r["series"]][0].append(r["date"])
            data[r["series"]][1].append(float(r["value"]))
    return {k: (np.array(d), np.array(v)) for k, (d, v) in data.items()}


def kernel(u):
    """Quartic kernel."""
    return 15 / 16 * np.clip(1 - u * u, 0, None) ** 2


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    _, p = load()["DAX"]
    y = 100 * (p[1:] / p[:-1] - 1)
    m, s, n = y.mean(), y.std(), len(y)
    iqr = np.subtract(*np.percentile(y, [75, 25]))
    h = 2.62 * 1.06 * min(s, iqr / 1.349) * n ** -.2                      # rule of thumb, transformed to the quartic kernel
    x = np.linspace(-5, 5, 401)
    f = np.array([kernel((y - g) / h).mean() / h for g in x])
    u = np.linspace(-1, 1, 401)
    g = (kernel(u) * np.exp(-.5 * ((x[:, None] - h * u - m) / s) ** 2) / (s * np.sqrt(2 * np.pi))).sum(1) * (u[1] - u[0])
    fig, ax = plt.subplots(figsize=(5.5, 2.7), layout="constrained")
    ax.plot(x, f, color="#0057D9", lw=1.3, label="DAX")
    ax.plot(x, g, color="#E84A00", lw=1.3, ls=":", label="normal")
    ax.set(xlabel="Daily return in %", ylabel="Density", ylim=(0, None))
    ax.legend(frameon=False)
    for a in np.ravel(ax):
        a.spines[["top", "right"]].set_visible(False)
    for e in ("pdf", "png"):
        fig.savefig(OUTPUT / f"SFEdaxReturnDistribution.{e}", dpi=200, transparent=True, metadata={"CreationDate": None, "ModDate": None} if e == "pdf" else {"Software": None})
    plt.close(fig)
    with (OUTPUT / "SFEdaxReturnDistribution.csv").open("w", newline="") as stream:
        c = csv.writer(stream)
        c.writerow(["x", "density", "normal"])
        c.writerows(np.round(np.column_stack([x, f, g]), 6))
    z = (y - m) / s
    return {"n": n, "h": float(h), "peak": float(f.max()), "peak_normal": float(g.max()), "skew": float((z ** 3).mean()), "kurt": float((z ** 4).mean()), "beyond3": int((np.abs(z) > 3).sum()), "beyond3_normal": float(n * .0026998)}


if __name__ == "__main__":
    for k, v in main().items():
        print(k, v)
