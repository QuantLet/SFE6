"""Traffic light approach: operating characteristics and exceedances of RMA and EMA for a bond portfolio (Sections 16.3 and 16.4.3, Table 16.2,
Figure 16.4).

Exact binomial probabilities of the zones and of the likelihood ratio test for 250 days, the exceedance probabilities of RMA and EMA
when the returns are i.i.d. normal (simulation, seed 2026), and the number of losses beyond the 1% VaR in the last 250 days.

Author: Daniel Traian Pele
"""
import csv
import sys
from pathlib import Path

import numpy as np
from scipy import stats

OUTPUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUTPUT.parent / "SFEVaRbank"))
from SFEVaRbank import GAMMA, N, Z99, ema, portfolios, rma  # noqa: E402

PROBS, DAYS = (.005, .01, .015, .02, .025, .03, .04, .05), 250


def lr_uc(k, n, a=.01):
    k = np.asarray(k, float)
    p = k / n
    with np.errstate(divide="ignore", invalid="ignore"):
        s = np.where(k > 0, k * np.log(p / a), 0) + np.where(k < n, (n - k) * np.log((1 - p) / (1 - a)), 0)
    return 2 * s


def region(n):
    """Smallest and largest number of exceedances that the 5% test of unconditional coverage accepts."""
    k = np.arange(n + 1)
    ok = k[lr_uc(k, n) < stats.chi2.ppf(.95, 1)]
    return int(ok[0]), int(ok[-1])


def simulate(paths=400000):
    """Probability that an i.i.d. N(0,1) return falls below the estimated 1% and 2.5% quantiles; only sigma is simulated."""
    rng, out = np.random.default_rng(2026), {}
    k = GAMMA ** np.arange(N) * (1 - GAMMA) / (1 - GAMMA ** N)
    out["RMA"] = np.sqrt(rng.chisquare(N, paths) / N)
    out["EMA"] = np.sqrt(np.concatenate([rng.chisquare(1, (paths // 40, N)) @ k for _ in range(40)]))
    return {m: (stats.norm.cdf(-Z99 * s).mean(), stats.norm.cdf(-Z99 * s).std() / np.sqrt(paths), stats.norm.cdf(stats.norm.ppf(.025) * s).mean()) for m, s in out.items()}


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    lo, hi = region(DAYS)
    table = {p: (stats.binom.cdf(4, DAYS, p), stats.binom.cdf(9, DAYS, p) - stats.binom.cdf(4, DAYS, p), stats.binom.sf(9, DAYS, p),
                 1 - stats.binom.cdf(hi, DAYS, p) + stats.binom.cdf(lo - 1, DAYS, p)) for p in PROBS}
    lo4, hi4 = region(4 * DAYS)
    power = {p: 1 - stats.binom.cdf(hi4, 4 * DAYS, p) + stats.binom.cdf(lo4 - 1, 4 * DAYS, p) for p in PROBS}
    d, Y, w = portfolios()["bonds"]
    L, out = Y @ w, {"table": table, "region": (lo, hi), "region1000": (lo4, hi4), "power1000": power, "iid": simulate()}
    fig, ax = plt.subplots(2, 1, figsize=(5.5, 3.8), sharex=True, sharey=True, layout="constrained")
    t = d.astype("datetime64[D]")
    count = {}
    for a, (m, f) in zip(ax, (("RMA", rma), ("EMA", ema))):
        h = (L < -Z99 * f(Y, w))[N:].astype(int)
        c = np.concatenate([[0], np.cumsum(h)])
        c = c[DAYS:] - c[:-DAYS]
        count[m] = c
        a.axhspan(4.5, 9.5, color="#FFD54A", alpha=.35, lw=0)
        a.axhspan(9.5, 16, color="#E84A00", alpha=.25, lw=0)
        a.step(t[N + DAYS - 1:], c, color="#0057D9", lw=.8, where="post")
        a.set_ylabel(m)
        a.set_ylim(0, 16)
        a.spines[["top", "right"]].set_visible(False)
        out[m] = {"green": float((c <= 4).mean()), "red": float((c >= 10).mean()), "max": int(c.max()), "when": str(d[N + DAYS - 1:][c.argmax()]), "hits": int(h.sum()), "n": len(h)}
    for e in ("pdf", "png"):
        fig.savefig(OUTPUT / f"SFEtrafficLight.{e}", dpi=200, transparent=True, metadata={"CreationDate": None, "ModDate": None} if e == "pdf" else {"Software": None})
    plt.close(fig)
    with (OUTPUT / "SFEtrafficLight.csv").open("w", newline="") as f:
        c = csv.writer(f)
        c.writerow(["date", "exceedances_RMA", "exceedances_EMA"])
        c.writerows(zip(d[N + DAYS - 1:], count["RMA"], count["EMA"]))
    return out


if __name__ == "__main__":
    for k, v in main().items():
        print(k, v)
