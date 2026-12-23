"""Rolling-origin forecasts of DAX returns and the log VIX (Section 12.11, Table 12.4, Figure 12.10).

At each origin an AR(p) with constant, p = 1 and 5, is estimated by least squares on the last W = 1000 observations and
iterated h = 1, 5, 20 steps ahead; no later observation is used. Targets: the h-day-ahead daily DAX log return (percent)
and the level of the log VIX h days ahead. Benchmarks: zero return, and no change of the log VIX. MSE ratio < 1 favours the AR model.
Diebold-Mariano statistic: positive values favour the AR model, Bartlett (Newey-West) variance with max(h - 1, 5) lags.
The in-sample R^2 is that of the AR(p) regression on the full sample.

Author: Daniel Traian Pele
"""
import csv
from pathlib import Path

import numpy as np

OUTPUT = Path(__file__).resolve().parent
W, HORIZONS, ORDERS = 1000, (1, 5, 20), (1, 5)


def load():
    raw, dates = {"DAX": [], "VIX": []}, {"DAX": [], "VIX": []}
    with (OUTPUT / "observations.csv").open() as f:
        for r in csv.DictReader(f):
            raw[r["series"]].append(float(r["value"]))
            dates[r["series"]].append(r["date"])
    return {"DAX": 100 * np.diff(np.log(raw["DAX"])), "VIX": np.log(raw["VIX"])}, {"DAX": dates["DAX"][1:], "VIX": dates["VIX"]}


def ols_ar(x, p):
    X = np.column_stack([np.ones(len(x) - p)] + [x[p - i:len(x) - i] for i in range(1, p + 1)])
    b = np.linalg.lstsq(X, x[p:], rcond=None)[0]
    return b, 1 - np.var(x[p:] - X @ b) / np.var(x[p:])


def forecasts(x, p):
    """Row i: forecasts made with the W observations up to origin W - 1 + i, for h = 1, ..., max(HORIZONS)."""
    H = max(HORIZONS)
    out = np.empty((len(x) - W, H))
    for i in range(len(out)):
        window = x[i:i + W]
        b = ols_ar(window, p)[0]
        past = list(window[-p:])
        for h in range(H):
            out[i, h] = b[0] + b[1:] @ np.array(past[::-1][:p])
            past.append(out[i, h])
    return out


def diebold_mariano(d, h):
    n, z = len(d), d - d.mean()
    lags = max(h - 1, 5)
    v = z @ z / n + 2 * sum((1 - j / (lags + 1)) * (z[j:] @ z[:-j]) / n for j in range(1, lags + 1))
    return float(d.mean() / np.sqrt(v / n))


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    data, dates = load()
    res, info, cumulative = {}, {}, {}
    for s, x in data.items():
        info[s] = {"n": len(x), "origins": len(x) - W, "first": dates[s][W], "last": dates[s][-1],
                   "r2": {p: float(ols_ar(x, p)[1]) for p in ORDERS}}
        for p in ORDERS:
            f = forecasts(x, p)
            for h in HORIZONS:
                target = x[W + h - 1:]
                fc = f[:len(target), h - 1]
                bench = np.zeros(len(target)) if s == "DAX" else x[W - 1:len(x) - h]
                e2, b2 = (target - fc) ** 2, (target - bench) ** 2
                res[s, p, h] = {"rmse": float(e2.mean() ** .5), "bench": float(b2.mean() ** .5),
                                "ratio": float(e2.mean() / b2.mean()), "dm": diebold_mariano(b2 - e2, h), "n": len(target)}
                if p == 1:
                    cumulative[s, h] = np.cumsum(b2 - e2) / b2.sum()
    with (OUTPUT / "SFEarimaForecast.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["series", "p", "h", "rmse_ar", "rmse_benchmark", "mse_ratio", "diebold_mariano", "forecasts"])
        for (s, p, h), r in res.items():
            w.writerow([s, p, h, round(r["rmse"], 6), round(r["bench"], 6), round(r["ratio"], 6), round(r["dm"], 4), r["n"]])

    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.8), layout="constrained")
    for ax, s, title in zip(axes, data, ("DAX returns vs. zero", "log VIX vs. no change")):
        for h, c in zip(HORIZONS, ("#0057D9", "#E84A00", "#BA007C")):
            y = cumulative[s, h]
            t = np.array(dates[s][W + h - 1:], dtype="datetime64[D]")
            ax.plot(t, 100 * y, color=c, lw=1, label=f"$h={h}$")
        ax.axhline(0, color="black", lw=.5)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_title(title, fontsize=9)
        ax.xaxis.set_major_locator(matplotlib.dates.YearLocator(2))
        ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%Y"))
    axes[0].set_ylabel("cumulative MSE gain (%)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3, frameon=False, fontsize=7.5)
    fig.savefig(OUTPUT / "SFEarimaForecast.pdf", transparent=True, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(OUTPUT / "SFEarimaForecast.png", dpi=180, transparent=True)
    plt.close(fig)
    return {"res": res, "info": info}


if __name__ == "__main__":
    r = main()
    print(r["info"])
    for k, v in r["res"].items():
        print(k, v)
