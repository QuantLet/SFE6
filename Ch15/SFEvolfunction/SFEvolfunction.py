"""Local linear estimates of the conditional variance function v(x) (Section 15.3, Figure 15.2).

Hourly returns of bitcoin, January 2022 to November 2026, and daily returns of the EUR/USD exchange rate, December 2016 to November
2026. f is estimated first; v is the regression of the squared residuals on the previous return (Fan and Yao, 1998). Quartic kernel;
the bandwidth is 1.5 standard deviations. Pointwise 95 percent intervals from the asymptotic normal distribution.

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


def analyse(p):
    y = 100 * (p[1:] / p[:-1] - 1)
    x, y = y[:-1], y[1:]
    h = 1.5 * x.std()
    grid = np.linspace(-2.5, 2.5, 51) * x.std()
    f = local_linear(x, y, grid, h)
    z2 = (y - np.interp(x, grid, f)) ** 2
    v = local_linear(x, z2, grid, h)
    v2 = local_linear(x, (z2 - np.interp(x, grid, v)) ** 2, grid, h)                     # conditional variance of Z^2
    density = np.array([kernel((x - g) / h).mean() / h for g in grid])
    se = np.sqrt(5 / 7 * np.maximum(v2, 0) / (len(x) * h * density))                       # 5/7 is the integral of K^2
    direct = local_linear(x, y * y, grid, h) - f ** 2
    fitted = np.interp(x, grid, v)
    return {"grid": grid, "f": f, "v": v, "se": se, "direct": direct, "n": len(x), "r2": 1 - ((z2 - fitted) ** 2).sum() / ((z2 - z2.mean()) ** 2).sum(), "h": h, "var": float(z2.mean())}


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    out = {k: analyse(p) for k, (_, p) in load().items()}
    fig, ax = plt.subplots(1, 2, figsize=(5.5, 2.7), layout="constrained")
    for a, (k, title) in zip(ax, (("BTC", "Bitcoin, hourly"), ("EURUSD", "EUR/USD, daily"))):
        r = out[k]
        a.fill_between(r["grid"], r["v"] - 1.96 * r["se"], r["v"] + 1.96 * r["se"], color="#0057D9", alpha=.2, lw=0)
        a.plot(r["grid"], r["v"], color="#0057D9", lw=1.3)
        a.axhline(r["var"], color="black", lw=.7, ls=":")
        a.set(title=title, xlabel="Previous return in %", ylim=(0, None))
    ax[0].set_ylabel(r"$\widehat v(x)$")
    for a in np.ravel(ax):
        a.spines[["top", "right"]].set_visible(False)
    for e in ("pdf", "png"):
        fig.savefig(OUTPUT / f"SFEvolfunction.{e}", dpi=200, transparent=True, metadata={"CreationDate": None, "ModDate": None} if e == "pdf" else {"Software": None})
    plt.close(fig)
    with (OUTPUT / "SFEvolfunction.csv").open("w", newline="") as f:
        c = csv.writer(f)
        c.writerow(["series", "x", "f", "v", "standard_error", "v_direct"])
        c.writerows([[k, *np.round(q, 6)] for k, r in out.items() for q in zip(r["grid"], r["f"], r["v"], r["se"], r["direct"])])
    res = {}
    for k, r in out.items():
        i = [0, 25, 50]
        res[k] = {"n": r["n"], "h": float(r["h"]), "r2": float(r["r2"]), "left": float(r["v"][0]), "centre": float(r["v"][25]), "right": float(r["v"][50]), "se": [float(r["se"][q]) for q in i],
                  "x": float(r["grid"][-1]), "max_direct_difference": float(np.abs(r["direct"] - r["v"]).max()), "sd": float(r["h"] / 1.5)}
    return res


if __name__ == "__main__":
    for k, v in main().items():
        print(k, v)
