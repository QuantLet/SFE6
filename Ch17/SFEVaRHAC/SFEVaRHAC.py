"""Value at Risk of a portfolio of Merck, ThyssenKrupp and Volkswagen with simple and hierarchical Archimedean copulae (Section 17.7.3,
Table 17.7, Figure 17.13), and general functions for hierarchical Gumbel copulae.

A hierarchical copula is written as a nested tuple (theta, child, child, ...), a child being an index or a further tuple.
Margins: empirical distribution of the GARCH residuals. Windows and forecasts as in SFEdynCop and SFEVaRcopulaSIM2ptv.

Author: Daniel Traian Pele
"""
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import special, stats

OUTPUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUTPUT.parent / "SFEVaRcopulaSIM2ptv"))
from SFEVaRcopulaSIM2ptv import EPS, LEVELS, NU, STEP, TQ, ZGRID, draws, rolling, summary, taus  # noqa: E402
from SFEdynCop import fit_t, fit_theta, pseudo  # noqa: E402
from SFEstaticCop import golden, log_gumbel, stable  # noqa: E402

NAMES = ("MRK", "TKA", "VOW")
MODELS = ("Gaussian", "t", "Gumbel", "HAC Gumbel", "Survival Gumbel", "Survival HAC")
SUB = ("1998-01-01", "2007-07-03")


# ---------------------------------------------------------------- hierarchical Gumbel copulae of any dimension
def leaves(tree):
    return [tree] if isinstance(tree, int) else [k for c in tree[1:] for k in leaves(c)]


def pair_theta(u, A, B, hi=30.):
    """Composite maximum likelihood over all pairs with one variable in A and the other in B."""
    pairs = [u[:, [i, j]] for i in A for j in B]
    return float(golden(lambda t: sum(log_gumbel(x, float(t)).sum() for x in pairs), 1.0001, hi))


def fit_hac(u, merge=0.):
    """Binary structure by successive joining of the closest groups; nodes whose parameters differ by less than merge are joined."""
    groups = [(k, [k], 99.) for k in range(u.shape[1])]
    T = np.array([[stats.kendalltau(a, b).statistic for a in u.T] for b in u.T])
    while len(groups) > 1:
        best = max(((T[np.ix_(groups[i][1], groups[j][1])].mean(), i, j) for i in range(len(groups)) for j in range(i)))
        a, b = groups[best[2]], groups[best[1]]
        th = min(pair_theta(u, a[1], b[1]), a[2], b[2])
        parts = [(g[0][1:] if isinstance(g[0], tuple) and g[2] - th < merge else (g[0],)) for g in (a, b)]
        kids = [c for x in parts for c in x]
        if len(kids) > 2:                               # re-estimate the parameter of a joined node from all pairs across its children
            v = [leaves(c) for c in kids]
            th = min(float(golden(lambda t: sum(log_gumbel(u[:, [i, j]], float(t)).sum() for m in range(len(v)) for n in range(m) for i in v[m] for j in v[n]), 1.0001, 30.)), *(c[0] for c in kids if isinstance(c, tuple)), 99.)
        groups = [g for k, g in enumerate(groups) if k not in best[1:]] + [((th, *kids), a[1] + b[1], th)]
    return groups[0][0]


def sample_hac(tree, rng, n):
    """n draws: the frailty of a nested node is a stable variable scaled by the frailty of its parent (McNeil, 2008)."""
    out = np.empty((n, len(leaves(tree))))

    def visit(node, V):
        for c in node[1:]:
            if isinstance(c, int):
                out[:, c] = np.exp(-(rng.standard_exponential(n) / V) ** (1 / node[0]))
            else:
                a = node[0] / c[0]
                visit(c, V ** (1 / a) * (stable(a, rng.random(n), rng.standard_exponential(n)) if a < 1 else 1.))
    visit(tree, stable(1 / tree[0], rng.random(n), rng.standard_exponential(n)))
    return np.clip(out, EPS, 1 - EPS)


# ---------------------------------------------------------------- three-dimensional rolling application
WT = np.array([stats.chi2.ppf(draws(7)[:, 3], v) for v in NU])


def fit_nested(u, tau):
    """Pair with the largest tau, its parameter and the parameter of the upper level in every window."""
    pairs = ((0, 1, 2), (0, 2, 1), (1, 2, 0))
    k = np.stack([tau[:, i, j] for i, j, _ in pairs]).argmax(0)
    P = np.array(pairs)[k]
    v = np.take_along_axis(u, P[:, None, :], 2)
    t1 = fit_theta(log_gumbel, v[..., :2], 1.0001, 8)
    t0 = golden(lambda t: log_gumbel(v[..., [0, 2]], t).sum(-1) + log_gumbel(v[..., [1, 2]], t).sum(-1), np.full(len(u), 1.0001), np.full(len(u), 8.), 30)
    return P, t1, np.minimum(t0, t1)


def block(args):
    model, p, mu, sig, ref = args
    V, out = draws(7), np.empty((len(mu), len(LEVELS)))
    n, E = special.ndtri(V[:, :3]), -np.log(V[:, :3])
    for i in range(len(mu)):
        if model in ("Gaussian", "t"):
            z = n @ np.linalg.cholesky(p[0][i]).T
            u = special.ndtr(z) if model == "Gaussian" else special.ndtr(np.interp(z * np.sqrt(NU[p[1][i]] / WT[p[1][i]])[:, None], TQ[p[1][i]], ZGRID))
        elif "HAC" in model:
            P, t1, t0 = (q[i] for q in p)
            m, a = stable(1 / t0, V[:, 3], -np.log(V[:, 4])), min(t0 / t1, 1 - 1e-9)
            w = m ** (1 / a) * stable(a, V[:, 5], -np.log(V[:, 6]))
            u = np.empty((len(V), 3))
            u[:, P[2]] = np.exp(-(E[:, 2] / m) ** (1 / t0))
            u[:, P[:2]] = np.exp(-(E[:, :2] / w[:, None]) ** (1 / t1))
        else:
            u = np.exp(-(E / stable(1 / p[0][i], V[:, 3], -np.log(V[:, 4]))[:, None]) ** (1 / p[0][i]))
        u = np.clip(1 - u if "Survival" in model else u, EPS, 1 - EPS)
        e = np.column_stack([np.interp(u[:, j], np.arange(1, len(r) + 1) / (len(r) + 1), r) for j, r in enumerate(ref)])
        out[i] = np.quantile(100 * np.expm1((mu[i] + sig[i] * e) / 100).mean(1), LEVELS)
    return out


def recursive(n=100000):
    """Upper level parameter: composite likelihood and the recursive estimator that treats z = C(u1, u2) as uniform."""
    out = {}
    for t0, t1 in ((1.25, 2.), (1.5, 4.), (2., 2.5)):
        u = sample_hac((t0, (t1, 0, 1), 2), np.random.default_rng(2026), n)
        z = np.exp(-((-np.log(u[:, :2])) ** t1).sum(1) ** (1 / t1))
        out[t0, t1] = pair_theta(u, [0, 1], [2]), float(golden(lambda t: log_gumbel(np.column_stack([z, u[:, 2]]), float(t)).sum(), 1.0001, 8)), float((z < .5).mean())
    return out


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    d, X, mu, sig, Z, ref = rolling(list(NAMES))
    L = 100 * np.expm1(X / 100).mean(1)
    tau, u = taus(Z), pseudo(Z, "ranks")
    z = special.ndtri(u)
    S = np.einsum("tni,tnj->tij", z, z)
    s = np.sqrt(np.einsum("tii->ti", S))
    P = {"Gaussian": (S / s[:, :, None] / s[:, None, :],), "t": fit_t(u, tau)}
    for pre, w in (("", u), ("Survival ", 1 - u)):
        P[pre + "Gumbel"] = (fit_theta(log_gumbel, w, 1.0001, 8),)
        P[pre + "HAC" + ("" if pre else " Gumbel")] = fit_nested(w, tau)
    jobs, keys = [], []
    for m in MODELS:
        for b, a in enumerate(range(0, len(d), STEP)):
            k = slice(a, a + STEP)
            jobs.append((m, tuple(q[k] for q in P[m]), mu[k], sig[k], [r[b] for r in ref]))
            keys.append((m, k))
    V = {m: np.empty((len(d), len(LEVELS))) for m in MODELS}
    with ProcessPoolExecutor(8) as pool:
        for (m, k), v in zip(keys, pool.map(block, jobs, chunksize=30)):
            V[m][k] = v
    old = (d >= SUB[0]) & (d <= SUB[1])
    res = {"all": {m: summary(L, v, old | True) for m, v in V.items()}, "old": {m: summary(L, v, old) for m, v in V.items()}}
    Pn, t1, t0 = P["HAC Gumbel"]
    x = d.astype("datetime64[D]")
    fig, ax = plt.subplots(figsize=(5.8, 2.7), layout="constrained")
    ax.plot(x, 1 - 1 / t1, color="#0057D9", lw=.9, label="HAC, lower level")
    ax.plot(x, 1 - 1 / P["Gumbel"][0], "--", color="#BA007C", lw=.9, label="simple Gumbel copula")
    ax.plot(x, 1 - 1 / t0, "-.", color="#E84A00", lw=.9, label="HAC, upper level")
    ax.set(ylabel=r"Kendall's $\tau$", ylim=(0, None))
    ax.legend(frameon=False, ncols=3, fontsize=8, loc="upper center", bbox_to_anchor=(.5, 1.17))
    ax.spines[["top", "right"]].set_visible(False)
    for e in ("pdf", "png"):
        fig.savefig(OUTPUT / f"SFEVaRHAC.{e}", dpi=200, transparent=True, metadata={"CreationDate": None, "ModDate": None} if e == "pdf" else {"Software": None})
    plt.close(fig)
    with (OUTPUT / "SFEVaRHAC.csv").open("w", newline="") as f:
        c = csv.writer(f)
        c.writerow(["period", "copula", "n", *(f"hits_{a}" for a in LEVELS), *(f"p_{a}" for a in LEVELS), "quantile_loss_1pct", "mean_VaR_1pct"])
        c.writerows([k, m, q["n"], *q["hits"], *(f"{x:.4f}" for x in q["p"]), f"{q['loss']:.5f}", f"{q['mean']:.4f}"] for k, o in res.items() for m, q in o.items())
    res["pairs"] = {"/".join(NAMES[i] for i in p): float((Pn[:, :2] == p).all(1).mean()) for p in ((0, 1), (0, 2), (1, 2))}
    res["tau"] = tau.mean(0).round(4).tolist()
    res["recursive"] = recursive()
    res["corr"] = float(min(np.corrcoef(V[a][:, 1], V[b][:, 1])[0, 1] for a in MODELS for b in MODELS))
    res["span"] = (str(d[0]), str(d[-1]))
    return res


if __name__ == "__main__":
    r = main()
    for k in ("all", "old"):
        for a, b in r[k].items():
            print(k, a, b["n"], b["hits"], [round(x, 3) for x in b["p"]], round(b["loss"], 4), round(b["mean"], 3))
    print({k: v for k, v in r.items() if k not in ("all", "old")})
