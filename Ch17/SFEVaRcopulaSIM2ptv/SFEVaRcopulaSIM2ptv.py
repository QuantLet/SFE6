"""Value at Risk of a portfolio of ThyssenKrupp and Volkswagen with time-varying copulae (Section 17.7.2, Table 17.6, Figure 17.11).

Equal amounts are invested in both stocks every day. For each day the P&L is simulated with 8192 quasi-random draws from the
estimated copula (see SFEdynCop) and with normal margins (IFM) or empirical margins of the GARCH residuals (CML).

Author: Daniel Traian Pele
"""
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import special, stats

OUTPUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUTPUT.parent / "SFEdynCop"))
from SFEdynCop import EPS, NU, STEP, TQ, ZGRID, fit_all, pseudo, rolling, taus  # noqa: E402
from SFEstaticCop import stable  # noqa: E402

M, LEVELS = 8192, (.05, .01, .005, .001)
FAMILIES = ("Gaussian", "t", "Clayton", "Gumbel", "Survival Gumbel")
SUB = ("1998-01-01", "2007-07-03")


def draws(k):
    """Fixed scrambled Sobol points in (0, 1)^k."""
    return np.clip(stats.qmc.Sobol(k, seed=2026).random(M), 1e-9, 1 - 1e-9)


def sample_block(args):
    """Uniform draws for a block of days: list of arrays (M, 2)."""
    family, p, V = args
    n1, n2 = special.ndtri(V[:, 0]), special.ndtri(V[:, 1])
    for q in zip(*p) if isinstance(p, tuple) else ((x,) for x in p):
        if family == "Gaussian":
            yield np.column_stack([V[:, 0], special.ndtr(q[0] * n1 + np.sqrt(1 - q[0] ** 2) * n2)])
        elif family == "t":
            w = np.sqrt(NU[q[1]] / WT[q[1]])
            x = np.column_stack([n1 * w, (q[0] * n1 + np.sqrt(1 - q[0] ** 2) * n2) * w])
            yield special.ndtr(np.interp(x, TQ[q[1]], ZGRID))
        elif family == "Clayton":
            t = q[0]
            yield np.column_stack([V[:, 0], (V[:, 0] ** -t * (V[:, 1] ** (-t / (1 + t)) - 1) + 1) ** (-1 / t)])
        else:
            m = stable(1 / q[0], V[:, 2], -np.log(V[:, 3]))
            u = np.exp(-(-np.log(V[:, :2]) / m[:, None]) ** (1 / q[0]))
            yield u if family == "Gumbel" else 1 - u


WT = np.array([stats.chi2.ppf(draws(4)[:, 2], v) for v in NU])


def block(args):
    """VaR forecasts of a block of days for one copula and one type of margins."""
    family, margins, p, mu, sig, loc, scale, ref = args
    out = np.empty((len(mu), len(LEVELS)))
    for i, u in enumerate(sample_block((family, p, draws(4)))):
        u = np.clip(u, EPS, 1 - EPS)
        if margins == "normal":
            e = loc[i] + scale[i] * special.ndtri(u)
        else:
            e = np.column_stack([np.interp(u[:, j], np.arange(1, len(r) + 1) / (len(r) + 1), r) for j, r in enumerate(ref)])
        out[i] = np.quantile(100 * np.expm1((mu[i] + sig[i] * e) / 100).mean(1), LEVELS)
    return out


def kupiec(N, n, a):
    f = lambda k, p: k * np.log(p) if k else 0.
    return float(stats.chi2.sf(2 * (f(N, N / n) + f(n - N, 1 - N / n) - f(N, a) - f(n - N, 1 - a)), 1))


def summary(L, V, k):
    """Exceedances, p-values of unconditional coverage and mean quantile loss at 1%."""
    h = [int((L[k] < V[k, i]).sum()) for i in range(len(LEVELS))]
    e = L[k] - V[k, 1]
    return {"n": int(k.sum()), "hits": h, "p": [kupiec(x, int(k.sum()), a) for x, a in zip(h, LEVELS)], "loss": float((e * (LEVELS[1] - (e < 0))).mean()), "mean": float(V[k, 1].mean())}


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    d, X, mu, sig, Z, ref = rolling(["TKA", "VOW"])
    L = 100 * np.expm1(X / 100).mean(1)
    tau, jobs, keys = taus(Z), [], []
    loc, scale = Z.mean(1), Z.std(1)
    for margins in ("normal", "empirical"):
        P = fit_all(pseudo(Z, "normal" if margins == "normal" else "ranks"), tau)
        for f in FAMILIES:
            for b, a in enumerate(range(0, len(d), STEP)):
                s = slice(a, a + STEP)
                jobs.append((f, margins, tuple(q[s] for q in P[f]) if f == "t" else P[f][s], mu[s], sig[s], loc[s], scale[s], [r[b] for r in ref]))
                keys.append((margins, f, s))
    V = {(m, f): np.empty((len(d), len(LEVELS))) for m in ("normal", "empirical") for f in FAMILIES}
    with ProcessPoolExecutor(8) as pool:
        for (m, f, s), v in zip(keys, pool.map(block, jobs, chunksize=30)):
            V[m, f][s] = v
    everything = np.ones(len(d), bool)
    old = (d >= SUB[0]) & (d <= SUB[1])
    res = {"all": {k: summary(L, v, everything) for k, v in V.items()}, "old": {k: summary(L, v, old) for k, v in V.items()}}
    fig, ax = plt.subplots(2, 1, figsize=(5.8, 4.6), sharex=True, layout="constrained")
    t = d.astype("datetime64[D]")
    for a, (m, f) in zip(ax, (("normal", "Gaussian"), ("empirical", "Survival Gumbel"))):
        v = V[m, f][:, 1]
        h = L < v
        a.plot(t, L, ".", ms=1.2, color="#9A9A9A", rasterized=True)
        a.plot(t, v, color="#0057D9", lw=.6)
        a.plot(t[h], L[h], "x", ms=3.5, mew=.8, color="#E84A00")
        a.set(ylim=(-32, 32), ylabel="P&L in %")
        a.set_title(f"{f} copula, {m} margins", fontsize=9)
        a.spines[["top", "right"]].set_visible(False)
    for e in ("pdf", "png"):
        fig.savefig(OUTPUT / f"SFEVaRcopulaSIM2ptv.{e}", dpi=200, transparent=True, metadata={"CreationDate": None, "ModDate": None} if e == "pdf" else {"Software": None})
    plt.close(fig)
    with (OUTPUT / "SFEVaRcopulaSIM2ptv.csv").open("w", newline="") as f:
        c = csv.writer(f)
        c.writerow(["period", "margins", "copula", "n", *(f"hits_{a}" for a in LEVELS), *(f"p_{a}" for a in LEVELS), "quantile_loss_1pct", "mean_VaR_1pct"])
        c.writerows([k, m, g, q["n"], *q["hits"], *(f"{x:.4f}" for x in q["p"]), f"{q['loss']:.5f}", f"{q['mean']:.4f}"] for k, o in res.items() for (m, g), q in o.items())
    res["clip"] = int((np.abs(L) > 32).sum())
    res["span"] = (str(d[0]), str(d[-1]))
    return res


if __name__ == "__main__":
    r = main()
    for k in ("all", "old"):
        for a, b in r[k].items():
            print(k, *a, b["n"], b["hits"], [round(x, 3) for x in b["p"]], round(b["loss"], 4), round(b["mean"], 3))
    print(r["clip"], r["span"])
