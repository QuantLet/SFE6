"""Does the variance of log prices grow linearly in time? Variance ratios and autocorrelations
of daily S&P 500 and bitcoin log returns, 2017 (2019 for bitcoin) to 25 November 2026.

Author: Daniel Traian Pele
"""
import csv
import math
from pathlib import Path

import numpy as np

OUTPUT = Path(__file__).resolve().parent
LAST = "2026-11-25"
WINDOWS = {"SP500": "2016-12-30", "BTC-USD.CC": "2019-01-01"}
HORIZONS = range(1, 21)


def history(series):
    with (OUTPUT / "observations.csv").open() as data:
        return {row["date"]: float(row["value"]) for row in csv.DictReader(data)
                if row["series"] == series}


def log_prices(series):
    prices = history(series)
    days = [d for d in sorted(prices) if WINDOWS[series] <= d <= LAST]
    return np.log([prices[d] for d in days]), days


def variance_ratio(x, k):
    """Var of overlapping k-step increments of the log price divided by k times the one-step variance."""
    one, many = np.diff(x), x[k:] - x[:-k]
    return np.var(many) / (k * np.var(one))


def robust_se(r, k):
    """Heteroskedasticity-consistent standard error of VR(k) of Lo and MacKinlay (1988)."""
    e2 = (r - r.mean())**2
    theta = sum((2 * (k - j) / k)**2 * len(r) * np.sum(e2[j:] * e2[:-j]) / np.sum(e2)**2 for j in range(1, k))
    return math.sqrt(theta / len(r))


def autocorr(r, lag=1):
    r = r - r.mean()
    return float(np.sum(r[lag:] * r[:-lag]) / np.sum(r * r))


def main():
    out = {}
    for series in WINDOWS:
        x, days = log_prices(series)
        r = np.diff(x)
        calm = np.array([not d.startswith("2020") for d in days[1:]])   # returns dated outside 2020
        n = len(r)
        out[series] = {"n": n, "vr": [variance_ratio(x, k) for k in HORIZONS],
                       "acf1": autocorr(r), "acf1_without_2020": autocorr(r[calm]), "acf1_squared": autocorr(r**2),
                       # standard error of the first autocorrelation under independence
                       "acf_band": 2 / math.sqrt(n),
                       # Lo-MacKinlay standard error of VR(k) under i.i.d. increments, k = 10
                       "vr10_se": math.sqrt(2 * (2 * 10 - 1) * (10 - 1) / (3 * 10 * n)),
                       "vr10_se_robust": robust_se(r, 10)}
        out[series]["vr10"] = out[series]["vr"][9]
    with (OUTPUT / "SFEvarianceRatio.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["k", "VR_SP500", "VR_BTC"])
        writer.writerows(zip(HORIZONS, out["SP500"]["vr"], out["BTC-USD.CC"]["vr"]))
    keys = ["n", "vr10", "vr10_se", "vr10_se_robust", "acf1", "acf1_without_2020", "acf1_squared", "acf_band"]
    with (OUTPUT / "SFEvarianceRatio_summary.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["series"] + keys)
        for series in out:
            writer.writerow([series] + [out[series][k] for k in keys])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(5.5, 2.95), layout="constrained")
    ax.spines[["top", "right"]].set_visible(False)
    k = list(HORIZONS)
    ax.plot(k, out["SP500"]["vr"], color="#0057D9", marker="o", ms=3, lw=1.2,
            label="S&P 500, 3 January 2017 to 25 November 2026")
    ax.plot(k, out["BTC-USD.CC"]["vr"], color="#E84A00", marker="s", ms=3, lw=1.2,
            label="Bitcoin, 2 January 2019 to 25 November 2026")
    ax.axhline(1, color="black", lw=1, label=r"Random walk: $\mathrm{Var}(X_{t+k}-X_t)=k\,\mathrm{Var}(Z_1)$")
    ax.set(xlabel=r"Horizon $k$ in days", ylabel=r"Variance ratio $VR(k)$", xlim=(0, 21), xticks=[1, 5, 10, 15, 20])
    fig.legend(loc="outside lower center", ncols=1, frameon=False, fontsize=8)
    fig.savefig(OUTPUT / "SFEvarianceRatio.pdf", transparent=True, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(OUTPUT / "SFEvarianceRatio.png", dpi=180, transparent=True)
    plt.close(fig)
    return {s: {key: out[s][key] for key in keys} | {"vr": out[s]["vr"]} for s in out}


if __name__ == "__main__":
    print(main())
