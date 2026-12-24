"""Copula parameters in moving windows of 250 days, ThyssenKrupp and Volkswagen 1998-2026 (Section 17.7.2, Figure 17.10).

The module also contains the rolling GARCH filter and the vectorised estimators that SFEVaRcopulaSIM2ptv and SFEVaRHAC use.
Every forecast uses past data only: the GARCH(1,1) parameters are estimated every 20 days from the last 2000 days (at least
500), the copula is estimated every day from the last 250 residuals.

Author: Daniel Traian Pele
"""
import csv
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy import special

OUTPUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUTPUT.parent / "SFEstaticCop"))
from SFEstaticCop import EPS, garch, golden, log_clayton, log_gumbel, returns  # noqa: E402

START, WINDOW, STEP, R = 500, 2000, 20, 250
NU = np.array([2.5, 3, 3.5, 4, 5, 6, 7, 8, 10, 12, 15, 20, 30, 50, 100])
ZGRID = np.linspace(-7, 7, 4001)
TQ = np.array([special.stdtrit(v, special.ndtr(ZGRID)) for v in NU])


def filter_series(x):
    """One-day forecasts of mean and volatility, windows of R residuals and sorted residuals of the estimation sample."""
    T = len(x)
    mu, sig, Z = np.empty(T), np.empty(T), np.empty((T, R))
    ref = []
    for t in range(START, T, STEP):
        a, b = max(0, t - WINDOW), min(t + STEP, T)
        p, _ = garch(x[a:t])
        e, s2 = x[a:b] - p[0], np.empty(b - a)
        s2[0] = np.var(x[a:t])
        for i in range(1, b - a):
            s2[i] = p[1] + p[2] * e[i - 1] ** 2 + p[3] * s2[i - 1]
        z = e / np.sqrt(s2)
        mu[t:b], sig[t:b] = p[0], np.sqrt(s2[t - a:])
        for s in range(t, b):
            Z[s] = z[s - a - R:s - a]
        ref.append(np.sort(z[:t - a]))
    return mu[START:], sig[START:], Z[START:], ref


def rolling(names):
    """Dates, returns, forecasts (mu, sigma), residual windows (T, R, d) and reference residuals."""
    d, X = returns(names)
    with ProcessPoolExecutor(len(names)) as pool:
        out = list(pool.map(filter_series, X.T))
    return d[START:], X[START:], np.column_stack([o[0] for o in out]), np.column_stack([o[1] for o in out]), np.stack([o[2] for o in out], -1), [o[3] for o in out]


def pseudo(Z, margins):
    """Pseudo observations in every window: normal margins (IFM) or ranks (CML)."""
    if margins == "normal":
        return np.clip(special.ndtr((Z - Z.mean(1, keepdims=True)) / Z.std(1, keepdims=True)), EPS, 1 - EPS)
    return (np.argsort(np.argsort(Z, axis=1), axis=1) + 1) / (Z.shape[1] + 1)


def threads(f, n, size, workers=4):
    """Apply f to blocks of windows in parallel threads and join the results."""
    with ThreadPoolExecutor(workers) as pool:
        return np.concatenate(list(pool.map(f, [slice(a, a + size) for a in range(0, n, size)])))


def taus(Z):
    """Kendall's tau of all pairs in every window, shape (T, d, d)."""
    T, n, d = Z.shape

    def one(k):
        out = np.tile(np.eye(d), (len(Z[k]), 1, 1))
        s = np.sign(Z[k][:, :, None] - Z[k][:, None]).astype(np.float32)
        for i in range(d):
            for j in range(i):
                out[:, i, j] = out[:, j, i] = np.einsum("tkl,tkl->t", s[..., i], s[..., j]) / (n * (n - 1))
        return out
    return threads(one, T, 50)


def fit_gauss(u):
    """Maximum likelihood estimate of the correlation of a bivariate Gaussian copula in every window."""
    z = special.ndtri(u)
    q, c = (z ** 2).sum((1, 2)), (z[..., 0] * z[..., 1]).sum(1)
    return golden(lambda r: -.5 * u.shape[1] * np.log(1 - r * r) - (r * r * q - 2 * r * c) / (2 * (1 - r * r)), np.full(len(u), -.99), np.full(len(u), .99))


def fit_theta(logpdf, u, lo, hi, n=30):
    return threads(lambda k: golden(lambda t: logpdf(u[k], t).sum(-1), np.full(len(u[k]), lo), np.full(len(u[k]), hi), n), len(u), 400)


def fit_t(u, tau):
    """Correlation matrices from Kendall's tau and index of the likelihood maximising nu in the grid NU."""
    P = np.sin(np.pi / 2 * tau)
    P[:, range(P.shape[1]), range(P.shape[1])] = 1
    d, inv, z = P.shape[1], np.linalg.inv(P), special.ndtri(u)
    ll = np.empty((len(u), len(NU)))
    for k, v in enumerate(NU):
        x = np.interp(z, ZGRID, TQ[k])
        q = np.einsum("tni,tij,tnj->tn", x, inv, x)
        ll[:, k] = u.shape[1] * (special.gammaln((v + d) / 2) + (d - 1) * special.gammaln(v / 2) - d * special.gammaln((v + 1) / 2)) - (v + d) / 2 * np.log1p(q / v).sum(1) + (v + 1) / 2 * np.log1p(x * x / v).sum((1, 2))
    return P, ll.argmax(1)


def fit_all(u, tau):
    """Bivariate copulae: parameters in every window."""
    P, k = fit_t(u, tau)
    return {"Gaussian": fit_gauss(u), "t": (P[:, 0, 1], k), "Clayton": fit_theta(log_clayton, u, .001, 12), "Gumbel": fit_theta(log_gumbel, u, 1.0001, 8), "Survival Gumbel": fit_theta(log_gumbel, 1 - u, 1.0001, 8)}


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy import stats
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    d, _, _, _, Z, _ = rolling(["TKA", "VOW"])
    tau = taus(Z)
    p = fit_all(pseudo(Z, "ranks"), tau)
    implied = {"Gaussian": 2 / np.pi * np.arcsin(p["Gaussian"]), "Clayton": p["Clayton"] / (p["Clayton"] + 2), "Gumbel": 1 - 1 / p["Gumbel"], "Survival Gumbel": 1 - 1 / p["Survival Gumbel"]}
    psi, nu = p["t"][0], NU[p["t"][1]]
    lam = 2 * stats.t.cdf(-np.sqrt((nu + 1) * (1 - psi) / (1 + psi)), nu + 1)
    x = d.astype("datetime64[D]")
    fig, ax = plt.subplots(2, 1, figsize=(5.8, 4.4), sharex=True, layout="constrained")
    for f, c, s in (("Gaussian", "#0057D9", "-"), ("Clayton", "#E84A00", "--"), ("Gumbel", "#BA007C", "-.")):
        ax[0].plot(x, implied[f], s, color=c, lw=.9, label=f)
    ax[0].set_ylabel(r"Kendall's $\tau$")
    ax[0].legend(frameon=False, ncols=3, fontsize=8, loc="upper center", bbox_to_anchor=(.5, 1.18))
    ax[1].plot(x, lam, color="#0057D9", lw=.9, label="$t$ copula")
    ax[1].plot(x, 2 - 2 ** (1 / p["Survival Gumbel"]), "--", color="#E84A00", lw=.9, label="survival Gumbel")
    ax[1].set_ylabel(r"tail dependence $\lambda_L$")
    ax[1].legend(frameon=False, ncols=2, fontsize=8, loc="upper right")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
        a.set_ylim(0, None)
    for e in ("pdf", "png"):
        fig.savefig(OUTPUT / f"SFEdynCop.{e}", dpi=200, transparent=True, metadata={"CreationDate": None, "ModDate": None} if e == "pdf" else {"Software": None})
    plt.close(fig)
    with (OUTPUT / "SFEdynCop.csv").open("w", newline="") as f:
        c = csv.writer(f)
        c.writerow(["date", "tau", "gaussian_psi", "clayton_theta", "gumbel_theta", "survival_gumbel_theta", "t_psi", "t_nu"])
        c.writerows([d[i], *(f"{v:.4f}" for v in (tau[i, 0, 1], p["Gaussian"][i], p["Clayton"][i], p["Gumbel"][i], p["Survival Gumbel"][i], psi[i])), f"{nu[i]:g}"] for i in range(0, len(d), 5))
    e = tau[:, 0, 1]
    return {"first": str(d[0]), "last": str(d[-1]), "n": len(d), "min": (float(e.min()), str(d[e.argmin()])), "max": (float(e.max()), str(d[e.argmax()])), "corr": {f: float(np.corrcoef(v, e)[0, 1]) for f, v in implied.items()},
            "mean": {f: float(v.mean()) for f, v in implied.items()} | {"tau": float(e.mean())}, "range": {k: (float(np.min(p[k])), float(np.max(p[k]))) for k in ("Gaussian", "Clayton", "Gumbel")}, "nu": [float(v) for v in np.quantile(nu, [.25, .5, .75])], "lam": (float(lam.mean()), float(lam.max()))}


if __name__ == "__main__":
    for k, v in main().items():
        print(k, v)
