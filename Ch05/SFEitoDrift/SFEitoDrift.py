"""The Ito correction mu* = mu - sigma^2/2 on daily S&P 500 and bitcoin prices.

Under geometric Brownian motion log S_t grows at the rate mu* = mu - sigma^2/2 (median path), while
log E[S_t] grows at mu. mu is estimated by log of the mean gross daily return, mu* by the mean log return,
both annualised (252 trading days for the S&P 500, 365 calendar days for bitcoin).
Author: Daniel Traian Pele
"""
import csv
from datetime import date
from pathlib import Path

import numpy as np

OUTPUT = Path(__file__).resolve().parent
SERIES = {"SP500": ("S&P 500", 252), "BTC-USD.CC": ("Bitcoin", 365)}


def load():
    data = {}
    with (OUTPUT / "observations.csv").open() as f:
        for row in csv.DictReader(f):
            data.setdefault(row["series"], []).append((date.fromisoformat(row["date"]), float(row["value"])))
    return data


def estimate(prices, days):
    r = np.diff(np.log(prices))
    mu_star = r.mean() * days
    mu = np.log(np.exp(r).mean()) * days
    sigma2 = r.var(ddof=1) * days
    return {"n": len(r), "mu": mu, "mu_star": mu_star, "sigma": np.sqrt(sigma2), "half_sigma2": sigma2 / 2,
            "gap": mu - mu_star}


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    data, results = load(), {}
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.95), layout="constrained")
    for ax, (key, (name, days)) in zip(axes, SERIES.items()):
        d, p = zip(*data[key])
        p = np.array(p)
        res = estimate(p, days)
        res.update(start=d[0], end=d[-1], s0=p[0], s1=p[-1])
        results[key] = res
        years = np.arange(len(p)) / days                    # time in years, one step per observation
        ax.spines[["top", "right"]].set_visible(False)
        ax.plot(d, np.log(p), color="#BA007C", lw=.7, label=f"{name}, {d[0].day} {d[0]:%B %Y} to {d[-1].day} {d[-1]:%B %Y}")
        ax.plot(d, np.log(p[0]) + res["mu"] * years, color="black", lw=1.1, label=r"$\log S_0+\hat\mu\,t$ ($\log$ of the mean)")
        ax.plot(d, np.log(p[0]) + res["mu_star"] * years, color="#E84A00", ls="--", lw=1.1,
                label=r"$\log S_0+(\hat\mu-\hat\sigma^2/2)\,t$ (median)")
        ax.set_title(name, fontsize=9)
        ax.set_ylabel(r"$\log S_t$")
        ax.xaxis.set_major_locator(mdates.YearLocator(2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.tick_params(axis="x", labelsize=8)
    h0, l0 = axes[0].get_legend_handles_labels()
    h1, l1 = axes[1].get_legend_handles_labels()
    fig.legend([h0[0], h1[0], h0[1], h0[2]], [l0[0], l1[0], l0[1], l0[2]], loc="outside lower center", ncols=2,
               frameon=False, fontsize=7)
    fig.savefig(OUTPUT / "SFEitoDrift.pdf", transparent=True, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(OUTPUT / "SFEitoDrift.png", dpi=180, transparent=True)
    plt.close(fig)
    with (OUTPUT / "SFEitoDrift_summary.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["series", "start", "end", "n_returns", "days_per_year", "mu", "mu_star", "sigma",
                         "half_sigma_squared", "mu_minus_mu_star"])
        for key, res in results.items():
            writer.writerow([key, res["start"], res["end"], res["n"], SERIES[key][1], round(res["mu"], 4),
                             round(res["mu_star"], 4), round(res["sigma"], 4), round(res["half_sigma2"], 4),
                             round(res["gap"], 4)])
    return results


if __name__ == "__main__":
    print(main())
