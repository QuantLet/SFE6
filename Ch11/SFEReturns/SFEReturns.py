"""Stylised facts of daily stock returns (Tables 11.1 and 11.2, Figure 11.3).

Daily log returns r_t = log(P_t/P_{t-1}) of the DAX, the FTSE 100 (iShares Core FTSE 100 ETF, dividend
adjusted) and 20 large German and 20 large British stocks, 1 December 2016 to 30 November 2026 (EODHD
adjusted closes). For every series: first order autocorrelation of r_t, r_t^2 and |r_t|, skewness S,
kurtosis Kurt (moment estimators) and the Bera-Jarque statistic BJ = n{S^2/6 + (Kurt-3)^2/24}.
Figure: sample ACF of r_t and |r_t| for the DAX and the FTSE 100, lags 1-100, with the band +-1.96/sqrt(n).

Author: Daniel Traian Pele
"""
import csv
from pathlib import Path

import numpy as np

OUTPUT = Path(__file__).resolve().parent
LAGS = 100


def load():
    with (OUTPUT / "observations.csv").open() as f:
        rows = list(csv.reader(f))
    names = rows[0][1:]
    series = {}
    for j, name in enumerate(names, start=1):
        x = np.array([float(r[j]) for r in rows[1:] if r[j] != ""])
        series[name] = x
    return names, series


def acf(x, lags):
    x = x - x.mean()
    d = np.dot(x, x)
    return np.array([np.dot(x[k:], x[:-k]) / d for k in range(1, lags + 1)])


def stats(price):
    r = np.diff(np.log(price))
    n = len(r)
    z = r - r.mean()
    m2 = np.mean(z ** 2)
    skew = np.mean(z ** 3) / m2 ** 1.5
    kurt = np.mean(z ** 4) / m2 ** 2
    return {"n": n, "rho_r": acf(r, 1)[0], "rho_r2": acf(r ** 2, 1)[0], "rho_abs": acf(np.abs(r), 1)[0],
            "skew": skew, "kurt": kurt, "bj": n * (skew ** 2 / 6 + (kurt - 3) ** 2 / 24), "r": r}


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    names, series = load()
    res = {name: stats(series[name]) for name in names}
    with (OUTPUT / "SFEReturns.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["series", "n", "rho1_r", "rho1_r2", "rho1_abs", "skewness", "kurtosis", "BJ"])
        for name in names:
            s = res[name]
            w.writerow([name, s["n"]] + [round(s[k], 6) for k in ("rho_r", "rho_r2", "rho_abs", "skew", "kurt", "bj")])
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 3.2), layout="constrained", sharey=True)
    lags = np.arange(1, LAGS + 1)
    for ax, name in zip(axes, ("DAX", "FTSE 100")):
        r = res[name]["r"]
        band = 1.96 / np.sqrt(len(r))
        ax.spines[["top", "right"]].set_visible(False)
        ax.axhspan(-band, band, color="grey", alpha=.18, lw=0)
        ax.axhline(0, color="black", lw=.5)
        ax.plot(lags, acf(np.abs(r), LAGS), color="#E84A00", lw=1.1, label=r"$|r_t|$")
        ax.vlines(lags, 0, acf(r, LAGS), color="#0057D9", lw=.9, label=r"$r_t$")
        ax.set_title(name, fontsize=9)
        ax.set_xlabel(r"Lag $\tau$")
        ax.set_xlim(0, LAGS)
    axes[0].set_ylabel(r"$\hat\rho_\tau$")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=2, frameon=False, fontsize=7.5)
    fig.savefig(OUTPUT / "SFEReturns.pdf", transparent=True, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(OUTPUT / "SFEReturns.png", dpi=180, transparent=True)
    plt.close(fig)
    for name in names:
        res[name].pop("r")
    for name in ("DAX", "FTSE 100"):
        r = np.diff(np.log(series[name]))
        a = acf(np.abs(r), LAGS)
        res[name]["acf_abs_50"] = a[49]
        res[name]["abs_above_band"] = int(np.sum(a > 1.96 / np.sqrt(len(r))))
    return {"names": names, "stats": res}


if __name__ == "__main__":
    out = main()
    for name in out["names"]:
        s = out["stats"][name]
        print(f"{name:22s} {s['rho_r']:8.4f} {s['rho_r2']:8.4f} {s['rho_abs']:8.4f} {s['skew']:7.2f} {s['kurt']:7.2f} {s['bj']:10.1f}")
