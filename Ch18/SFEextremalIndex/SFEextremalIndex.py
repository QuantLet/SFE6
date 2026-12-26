"""Extremal index of the portfolio losses and of their GARCH(1,1) residuals as a function of the threshold (Section 18.5,
Figure 18.17).

Author: Daniel Traian Pele
"""
import csv
import sys
from pathlib import Path

import numpy as np

OUTPUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUTPUT.parent / "SFEclose"))
from SFEclose import losses, pyplot, save  # noqa: E402


def blocks_index(x, u, l):
    """Blocks estimator of the extremal index with blocks of l observations."""
    x = x[len(x) % l:]
    b = (x.reshape(-1, l).max(axis=1) > u).mean()
    return float(min(np.log(1 - b) / np.log(1 - (x > u).mean()) / l, 1)) if b < 1 else np.nan


def intervals_index(x, u):
    """Intervals estimator of Ferro and Segers (2003)."""
    t = np.diff(np.flatnonzero(x > u)).astype(float)
    if t.max() <= 2:
        v = 2 * t.sum() ** 2 / (len(t) * (t ** 2).sum())
    else:
        v = 2 * (t - 1).sum() ** 2 / (len(t) * ((t - 1) * (t - 2)).sum())
    return float(min(v, 1))


def garch_residuals(x):
    from arch import arch_model
    r = arch_model(x, mean="Constant", vol="GARCH", p=1, q=1, rescale=False).fit(disp="off")
    return np.asarray(r.std_resid), r.params.to_numpy()


def arch_index(a, n=1000000, steps=100, seed=2026):
    """Extremal index of an ARCH(1) process with parameter a and normal innovations. Given an extreme value X_0 > u, X_0/u has a
    Pareto distribution and X_t behaves like |X_{t-1}| sqrt(a) Z_t; the index is the probability that no later value exceeds u."""
    from scipy import optimize, special
    k = optimize.brentq(lambda v: v * np.log(2 * a) + special.gammaln(v + .5) - special.gammaln(.5), .51, 60)    # E(a Z^2)^k = 1
    rng = np.random.default_rng(seed)
    v = rng.random(n) ** (-1 / k)                           # (X_0/u)^2 given X_0 > u
    later = np.zeros(n, bool)
    for _ in range(steps):
        z = rng.standard_normal(n)
        v = a * v * z ** 2
        later |= (v > 1) & (z > 0)
    return float(1 - later.mean())


def main():
    plt = pyplot()
    x = losses()[1]
    z, theta = garch_residuals(x)
    Q = np.arange(.90, .9951, .0025)
    rng = np.random.default_rng(2026)
    fig, ax = plt.subplots(1, 2, figsize=(5.8, 2.9), sharey=True, layout="constrained")
    out = {"alpha": float(theta[2]), "beta": float(theta[3])}
    for a, v, t in zip(ax, (x, z), ("losses", "GARCH residuals")):
        B = [blocks_index(v, np.quantile(v, q), 20) for q in Q]
        I = [intervals_index(v, np.quantile(v, q)) for q in Q]
        w = rng.permutation(v)
        P = [intervals_index(w, np.quantile(w, q)) for q in Q]
        a.plot(Q, B, color="#0057D9", lw=1.2, label="blocks")
        a.plot(Q, I, "--", color="#E84A00", lw=1.2, label="intervals")
        a.plot(Q, P, ":", color="#7A7A7A", lw=1.2, label="intervals, permuted")
        a.set(xlabel="probability level of $u$", ylim=(0, 1.05))
        a.set_title(t, fontsize=9)
        i = int(np.argmin(abs(Q - .95)))
        j = int(np.argmin(abs(Q - .99)))
        out[t] = {"blocks95": B[i], "intervals95": I[i], "blocks99": B[j], "intervals99": I[j]}
    ax[0].set_ylabel(r"$\hat{\delta}$")
    ax[1].legend(frameon=False, fontsize=8, loc="lower right")
    save(fig, OUTPUT / "SFEextremalIndex")
    # declustering: maxima of the clusters that the intervals estimator identifies
    sys.path.insert(0, str(OUTPUT.parent / "SFEtailGPareto"))
    from SFEtailGPareto import gpd_fit
    u = np.sort(x)[-round(.05 * len(x)) - 1]
    pos = np.flatnonzero(x > u)
    gap = np.diff(pos)
    c = round(intervals_index(x, u) * (len(pos) - 1))
    cut = np.sort(np.argsort(-gap, kind="stable")[:c - 1])
    groups = np.split(pos, cut + 1)
    y = np.array([x[g].max() for g in groups]) - u
    g, b = gpd_fit(y)
    out["clusters"] = {"n": len(groups), "gamma": g, "se": (1 + g) / len(y) ** .5, "beta": b, "size": len(pos) / len(groups)}
    out["arch"] = arch_index(.5)
    with (OUTPUT / "SFEextremalIndex.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["series", "level", "blocks", "intervals"])
        for n in ("losses", "GARCH residuals"):
            w.writerows([n, q, f"{out[n]['blocks' + q]:.4f}", f"{out[n]['intervals' + q]:.4f}"] for q in ("95", "99"))
    return out


if __name__ == "__main__":
    print(main())
