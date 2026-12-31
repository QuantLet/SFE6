"""Estimation error of neural network, local linear and linear regression as a function of the dimension p (Section 19.3, Figure 19.11).

X ~ N(0, I_p), T = 1000, noise variance 0.25, 24 samples. Two regression functions with the same variance for every p:
  single index  f(x) = sin(2 a'x), a = (1, ..., 1)' / sqrt(p)
  additive      f(x) = sum_j sin(2 x_j) / sqrt(p)
Network with 20 neurons, mean of 5 networks with early stopping; kernel bandwidth from the last 20% of the sample.

Author: Daniel Traian Pele
"""
import os
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

OUTPUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUTPUT.parent / "SFEnnfit"))
from SFEnnfit import BLUE, GREY, RED, pyplot, save, train, write  # noqa: E402

DIMENSIONS, T, SIGMA, R = (1, 2, 3, 5, 10, 20), 1000, .5, 24


def index(x):
    return np.sin(2 * x.sum(axis=1) / x.shape[1] ** .5)


def additive(x):
    return np.sin(2 * x).sum(axis=1) / x.shape[1] ** .5


def local_linear(x, z, u, h):
    """Local linear estimator with a Gaussian product kernel and a small ridge term."""
    d2 = ((u[:, None] - x[None]) ** 2).sum(axis=2)
    k = np.exp(-.5 * (d2 - d2.min(axis=1, keepdims=True)) / h ** 2)
    X = np.concatenate([np.ones((len(u), len(x), 1)), x[None] - u[:, None]], axis=2)
    A = np.einsum("ut,uti,utj->uij", k, X, X, optimize=True) + 1e-3 * np.eye(x.shape[1] + 1)
    return np.linalg.solve(A, np.einsum("ut,uti,t->ui", k, X, z, optimize=True)[..., None])[:, 0, 0]


def task(a):
    name, p, r = a
    f, rng = {"index": index, "additive": additive}[name], np.random.default_rng([2026, p, r])
    x, u = rng.standard_normal((T, p)), rng.standard_normal((300, p))
    z, m, n = f(x) + SIGMA * rng.standard_normal(T), f(u), int(.8 * T)
    net = train(x, z[:, None], lambda y, v: ((y - v) ** 2)[..., 0], (p, 20, 1), members=5, seed=r, steps=300, batch=100, rate=.01, patience=25)
    hs = np.geomspace(.1, 5, 12)
    cv = [((local_linear(x[:n], z[:n], x[n:], h) - z[n:]) ** 2).mean() for h in hs]
    X = np.c_[np.ones(T), x]
    lin = np.c_[np.ones(300), u] @ np.linalg.lstsq(X, z, rcond=None)[0]
    return name, p, [((e - m) ** 2).mean() for e in (net(u).mean(axis=0)[:, 0], local_linear(x, z, u, hs[int(np.argmin(cv))]), lin)]


def main():
    from concurrent.futures import ProcessPoolExecutor
    plt, res = pyplot(), {}
    with ProcessPoolExecutor(max_workers=8) as pool:
        for n, p, e in pool.map(task, [(n, p, r) for n in ("index", "additive") for p in DIMENSIONS for r in range(R)], chunksize=5):
            res.setdefault((n, p), []).append(e)
    out = {k: dict(zip(("network", "kernel", "linear"), (float(v) for v in np.sqrt(np.mean(e, axis=0) / .5)))) for k, e in res.items()}
    fig, ax = plt.subplots(1, 2, figsize=(6.2, 2.6), sharey=True, layout="constrained")
    for a, n, lab in zip(ax, ("index", "additive"), ("single index", "additive")):
        for m, c, s in (("network", BLUE, "o-"), ("kernel", RED, "s--"), ("linear", GREY, "^:")):
            a.plot(range(len(DIMENSIONS)), [out[n, p][m] for p in DIMENSIONS], s, color=c, ms=4, label={"network": "neural network", "kernel": "local linear", "linear": "linear regression"}[m])
        a.set_xticks(range(len(DIMENSIONS)), DIMENSIONS)
        a.set(xlabel="dimension $p$", ylim=(0, 1.3))
        a.set_title(lab, fontsize=9)
    ax[0].set_ylabel("relative error")
    ax[0].legend(frameon=False, fontsize=8)
    save(fig, OUTPUT / "SFEnncurse")
    write(OUTPUT / "SFEnncurse.csv", ["function", "p", "network", "kernel", "linear"], [(n, p, *v.values()) for (n, p), v in out.items()])
    return out


if __name__ == "__main__":
    for k, v in main().items():
        print(k, v)
