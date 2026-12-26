"""Return levels of the largest daily loss of a year of the S&P 500, 1928 to 2025 (Section 18.3.1, Figure 18.9).

Author: Daniel Traian Pele
"""
import csv
import sys
from pathlib import Path

import numpy as np

OUTPUT = Path(__file__).resolve().parent
for _n in ("SFEclose", "SFEtailGEV"):
    sys.path.insert(0, str(OUTPUT.parent / _n))
from SFEclose import losses, pyplot, save  # noqa: E402
from SFEtailGEV import gev_cdf, gev_fit, gev_quantile  # noqa: E402


def main():
    plt = pyplot()
    d, x = losses("GSPC")
    y = d.astype("datetime64[Y]").astype(int) + 1970
    years = np.arange(1928, 2026)
    m = np.array([x[y == j].max() for j in years])
    p, V = gev_fit(m, cov=True)
    old = gev_fit(m[years < 1987])
    crash = m[years == 1987][0]
    T = np.geomspace(1.05, 1000, 80)
    rng, B = np.random.default_rng(2026), 400
    boot = [gev_fit(gev_quantile(rng.random(len(m)), *p)) for _ in range(B)]
    band = np.quantile([[gev_quantile(1 - 1 / t, *b) for t in T] for b in boot], [.025, .975], axis=0)
    period = {k: 1 / (1 - gev_cdf(crash, *q)) for k, q in (("all", p), ("old", old))}
    pb = np.quantile([1 / max(1 - float(gev_cdf(crash, *b)), 1e-12) for b in boot], [.025, .975])
    fig, ax = plt.subplots(figsize=(5.8, 3), layout="constrained")
    ax.fill_between(T, *band, color="#0057D9", alpha=.15, lw=0)
    ax.plot(T, gev_quantile(1 - 1 / T, *p), color="#0057D9", lw=1.2)
    s = np.sort(m)
    pos = 1 / (1 - (np.arange(1, len(s) + 1) - .5) / len(s))
    ax.plot(pos, s, "o", ms=3, color="#E84A00")
    ax.annotate("1987", (pos[-1], s[-1]), xytext=(-6, 2), textcoords="offset points", fontsize=8, ha="right")
    ax.set(xscale="log", xlabel="return period in years", ylabel="largest daily loss in %", ylim=(0, 45))
    ax.set_xticks([1, 2, 5, 10, 20, 50, 100, 200, 500, 1000], ["1", "2", "5", "10", "20", "50", "100", "200", "500", "1000"])
    ax.minorticks_off()
    save(fig, OUTPUT / "SFEreturnLevel")
    r = {f"level{t}": float(gev_quantile(1 - 1 / t, *p)) for t in (10, 50, 100)}
    i = {t: np.quantile([gev_quantile(1 - 1 / t, *b) for b in boot], [.025, .975]) for t in (50, 100)}
    out = {"years": len(m), "gamma": p[0], "se": float(V[0, 0] ** .5), "mu": p[1], "sigma": p[2], "gamma_old": old[0], "crash": float(crash), "period": float(period["all"]), "period_low": float(pb[0]),
           "period_high": float(pb[1]), "period_old": float(period["old"]), **r, "low50": float(i[50][0]), "high50": float(i[50][1]), "low100": float(i[100][0]), "high100": float(i[100][1]),
           "second": float(s[-2]), "second_year": int(years[m.argsort()[-2]])}
    with (OUTPUT / "SFEreturnLevel.csv").open("w", newline="") as f:
        csv.writer(f).writerows([k, f"{v:.5g}"] for k, v in out.items())
    return out


if __name__ == "__main__":
    print(main())
