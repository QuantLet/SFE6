"""Local linear estimates of the news impact curve sigma^2(y) of the DAX and of bitcoin (Section 15.5, Figure 15.4).

Model Y_t = sigma(Y_{t-1}) xi_t, simple daily returns, quartic kernel, bandwidth 1.5 standard deviations. The dotted line is the
curve reflected at zero. DAX December 2016 to November 2026, bitcoin January 2018 to November 2026. Standard errors of the difference
between v(-x) and v(x) from the asymptotic distribution.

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


def local_linear(x, y, grid, h):
    """Local linear estimate at the grid points (first component of the weighted least squares solution)."""
    out = np.empty(len(grid))
    for i, g in enumerate(grid):
        use = np.abs(x - g) < h
        d, z = x[use] - g, y[use]
        k = kernel(d / h)
        s0, s1, s2 = k.sum(), k @ d, k @ (d * d)
        out[i] = (s2 * (k @ z) - s1 * (k @ (d * z))) / (s0 * s2 - s1 * s1)
    return out


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    fig, ax = plt.subplots(1, 2, figsize=(5.5, 2.7), layout="constrained")
    out, rows = {}, []
    data = load()
    for a, (k, title) in zip(ax, (("DAX", "DAX"), ("BTC", "Bitcoin"))):
        p = data[k][1]
        y = 100 * (p[1:] / p[:-1] - 1)
        x, z = y[:-1], y[1:] ** 2
        s = x.std()
        h, grid = 1.5 * s, np.linspace(-2.5, 2.5, 51) * s
        v = local_linear(x, z, grid, h)
        w = local_linear(x, (z - np.interp(x, grid, v)) ** 2, grid, h)
        density = np.array([kernel((x - g) / h).mean() / h for g in grid])
        se = np.sqrt(5 / 7 * np.maximum(w, 0) / (len(x) * h * density))
        a.plot(grid, v, color="#0057D9", lw=1.3)
        a.plot(grid, v[::-1], color="#E84A00", lw=1, ls=":")
        a.set(title=title, xlabel="Previous return in %", ylim=(0, None))
        rows += [[k, *np.round(q, 6)] for q in zip(grid, v, se)]
        out[k] = {"sd": float(s), "centre": float(v[25]), **{f"{c}sd": [float(v[25 - 10 * c]), float(v[25 + 10 * c]), float((v[25 - 10 * c] - v[25 + 10 * c]) / np.hypot(se[25 - 10 * c], se[25 + 10 * c]))] for c in (1, 2)}}
    ax[0].set_ylabel(r"$\widehat\sigma^2(y)$")
    for a in np.ravel(ax):
        a.spines[["top", "right"]].set_visible(False)
    for e in ("pdf", "png"):
        fig.savefig(OUTPUT / f"SFENewsImpactCurve.{e}", dpi=200, transparent=True, metadata={"CreationDate": None, "ModDate": None} if e == "pdf" else {"Software": None})
    plt.close(fig)
    with (OUTPUT / "SFENewsImpactCurve.csv").open("w", newline="") as f:
        c = csv.writer(f)
        c.writerow(["series", "y", "sigma2", "standard_error"])
        c.writerows(rows)
    return out


if __name__ == "__main__":
    for k, v in main().items():
        print(k, v)
