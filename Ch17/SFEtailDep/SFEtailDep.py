"""Tail dependence of four pairs of assets: empirical functions of lower and upper tail dependence of the GARCH residuals and
fitted copulae (Section 17.3, Table 17.2, Figure 17.5).

Author: Daniel Traian Pele
"""
import csv
import sys
from pathlib import Path

import numpy as np
from scipy import stats

OUTPUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUTPUT.parent / "SFEstaticCop"))
from SFEstaticCop import cdf, dependence, fit, loglik, ranks, residuals, returns  # noqa: E402


PAIRS = {("TKA", "VOW"): "1997-12-01", ("EWG", "EWU"): "1997-12-01", ("EWC", "SPY"): "1997-12-01", ("BTC", "ETH"): "2017-01-01"}
Q = np.arange(.02, .501, .01)


def empirical(u, q):
    """Estimates of C(q, q)/q and of the corresponding probability in the upper tail."""
    return np.array([(u.max(1) <= x).mean() / x for x in q]), np.array([(u.min(1) >= 1 - x).mean() / x for x in q])


def model(f, p, q):
    U = np.column_stack([q, q])
    lo = cdf(f, U, p, 4000) / q
    return lo, (2 * q - 1 + cdf(f, 1 - U, p, 4000)) / q


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    out = {}
    for k, start in PAIRS.items():
        d, X = returns(list(k), start)
        u = ranks(residuals(X))
        p = {f: fit(f, u) for f in ("Gaussian", "t", "Survival Gumbel")}
        lo, up = empirical(u, Q)
        i = int(np.argmin(abs(Q - .05)))
        rng, n = np.random.default_rng(2026), len(u)
        diff = []
        for _ in range(1000):                          # block bootstrap of the asymmetry, blocks of 20 days
            v = u[(rng.integers(0, n - 20, n // 20 + 1)[:, None] + np.arange(20)).ravel()[:n]]
            a, b = empirical(v, [.05])
            diff.append(a[0] - b[0])
        out[k] = {"n": n, "last": str(d[-1]), "tau": float(stats.kendalltau(*u.T).statistic), "psi": p["Gaussian"][0], "nu": p["t"][1], "lam": float(dependence("t", p["t"])[1]), "lower": float(lo[i]), "upper": float(up[i]),
                  "gauss": float(model("Gaussian", p["Gaussian"], Q)[0][i]), "tq": float(model("t", p["t"], Q)[0][i]), "se": float(np.std(diff, ddof=1)),
                  "aic": {f: 2 * len(q) - 2 * float(loglik(f, u, q).sum()) for f, q in p.items()}, "curves": (lo, up, model("Gaussian", p["Gaussian"], Q), model("t", p["t"], Q))}
    fig, ax = plt.subplots(1, 2, figsize=(5.8, 2.9), sharey=True, layout="constrained")
    for a, k, t in zip(ax, (("TKA", "VOW"), ("BTC", "ETH")), ("ThyssenKrupp and Volkswagen", "bitcoin and ether")):
        lo, up, g, s = out[k]["curves"]
        x = np.r_[Q, 1 - Q[::-1]]
        a.plot(x, np.r_[lo, up[::-1]], color="#7A7A7A", lw=1.6, label="data")
        a.plot(x, np.r_[g[0], g[1][::-1]], "--", color="#0057D9", lw=1, label="Gaussian")
        a.plot(x, np.r_[s[0], s[1][::-1]], color="#E84A00", lw=1, label="$t$")
        a.set(xlabel="$q$", ylim=(0, 1))
        a.set_title(t, fontsize=9)
        a.spines[["top", "right"]].set_visible(False)
    ax[0].set_ylabel("conditional probability")
    ax[0].legend(frameon=False, fontsize=8, loc="lower center")
    for e in ("pdf", "png"):
        fig.savefig(OUTPUT / f"SFEtailDep.{e}", dpi=200, transparent=True, metadata={"CreationDate": None, "ModDate": None} if e == "pdf" else {"Software": None})
    plt.close(fig)
    for o in out.values():
        o.pop("curves")
    with (OUTPUT / "SFEtailDep.csv").open("w", newline="") as f:
        c = csv.writer(f)
        keys = [x for x in next(iter(out.values())) if x not in ("aic", "last")]
        c.writerow(["pair", *keys])
        c.writerows(["-".join(k), *(f"{o[x]:.5g}" for x in keys)] for k, o in out.items())
    return out


if __name__ == "__main__":
    print(main())
