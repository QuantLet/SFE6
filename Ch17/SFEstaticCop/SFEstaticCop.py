"""Static copulae for the GARCH residuals of ThyssenKrupp and Volkswagen (Section 17.7.2, Tables 17.4 and 17.5, Figure 17.9).

This Quantlet also holds the data (observations.csv) and the copula functions that the other Quantlets of Chapter 17 use.
Parameters: Gaussian psi; t (psi, nu); Clayton, Gumbel and survival Gumbel theta. Estimation: psi of the t copula from
Kendall's tau, all other parameters by (pseudo) maximum likelihood. Goodness of fit: Cramer-von Mises statistic S_n of
Genest, Remillard and Beaudoin (2009) with parametric bootstrap.

Author: Daniel Traian Pele
"""
import csv
from pathlib import Path

import numpy as np
from scipy import special, stats

OUTPUT = Path(__file__).resolve().parent
FAMILIES = ("Gaussian", "t", "Clayton", "Gumbel", "Survival Gumbel")
PERIODS = {"A": ("1997-12-01", "2007-07-03"), "B": ("2017-06-01", "2026-11-30")}
EPS = 1e-10


# ---------------------------------------------------------------- data
def prices(names):
    """Dates and price matrix of the named series."""
    data = {n: {} for n in names}
    with (OUTPUT / "observations.csv").open() as f:
        for r in csv.DictReader(f):
            if r["series"] in data:
                data[r["series"]][r["date"]] = float(r["value"])
    days = sorted(set.intersection(*(set(v) for v in data.values())))
    return np.array(days), np.array([[data[n][d] for n in names] for d in days])


def returns(names, start="0", end="9"):
    """Log returns in percent within the period."""
    d, p = prices(names)
    x = 100 * np.diff(np.log(p), axis=0)
    k = (d[1:] >= start) & (d[1:] <= end)
    return d[1:][k], x[k]


def garch(x):
    """Gaussian quasi maximum likelihood fit of a GARCH(1,1) with constant mean: parameters and conditional volatility."""
    from arch import arch_model
    r = arch_model(x, mean="Constant", vol="GARCH", p=1, q=1, rescale=False).fit(disp="off", show_warning=False)
    return np.asarray(r.params), np.asarray(r.conditional_volatility)


def residuals(X):
    out = []
    for x in X.T:
        p, s = garch(x)
        out.append((x - p[0]) / s)
    return np.column_stack(out)


def ranks(z):
    """Pseudo observations: ranks divided by n + 1."""
    return stats.rankdata(z, axis=0) / (len(z) + 1)


# ---------------------------------------------------------------- copulae: log densities (u has shape (..., d))
def log_gauss(u, psi):
    """Gaussian copula with correlation matrix or, for d = 2, correlation psi."""
    R = np.array([[1, psi], [psi, 1.]]) if np.ndim(psi) == 0 else psi
    z = special.ndtri(u)
    return -.5 * np.linalg.slogdet(R)[1] - .5 * np.einsum("...i,ij,...j", z, np.linalg.inv(R) - np.eye(len(R)), z)


def log_t(u, psi, nu):
    R = np.array([[1, psi], [psi, 1.]]) if np.ndim(psi) == 0 else psi
    d = len(R)
    z = special.stdtrit(nu, u)
    q = np.einsum("...i,ij,...j", z, np.linalg.inv(R), z)
    return (special.gammaln((nu + d) / 2) + (d - 1) * special.gammaln(nu / 2) - d * special.gammaln((nu + 1) / 2) - .5 * np.linalg.slogdet(R)[1]
            - (nu + d) / 2 * np.log1p(q / nu) + (nu + 1) / 2 * np.log1p(z * z / nu).sum(-1))


def log_clayton(u, th):
    d = u.shape[-1]
    th = np.asarray(th)[..., None] if np.ndim(th) else th
    s = (u ** -(np.asarray(th)[..., None] if np.ndim(th) else th)).sum(-1) - d + 1
    return sum(np.log1p(j * th) for j in range(1, d)) - (th + 1) * np.log(u).sum(-1) - (1 / th + d) * np.log(s)


def log_gumbel(u, th):
    """Gumbel copula for d = 2 or 3."""
    d = u.shape[-1]
    th = np.asarray(th)[..., None] if np.ndim(th) else th
    a = 1 / th
    lx = np.log(-np.log(u))
    m = lx.max(-1)
    lt = th * m + np.log(np.exp((np.asarray(th)[..., None] if np.ndim(th) else th) * (lx - m[..., None])).sum(-1))
    w = np.exp(a * lt)
    poly = a * a * w * w + a * (1 - a) * w if d == 2 else a ** 3 * w ** 3 + 3 * a * a * (1 - a) * w * w + a * (1 - a) * (2 - a) * w
    return -w + np.log(poly) - d * lt + d * np.log(th) + (th - 1) * lx.sum(-1) - np.log(u).sum(-1)


# ---------------------------------------------------------------- estimation
def golden(f, lo, hi, n=40):
    """Maximise f elementwise over [lo, hi] by golden section search."""
    g = (np.sqrt(5) - 1) / 2
    lo, hi = np.array(lo, float), np.array(hi, float)
    a, b = hi - g * (hi - lo), lo + g * (hi - lo)
    fa, fb = f(a), f(b)
    for _ in range(n):
        left = fa > fb
        hi, lo = np.where(left, b, hi), np.where(left, lo, a)
        a, b, = hi - g * (hi - lo), lo + g * (hi - lo)
        fa, fb = f(a), f(b)
    return (lo + hi) / 2


def tau_matrix(u):
    d = u.shape[1]
    R = np.eye(d)
    for i in range(d):
        for j in range(i):
            R[i, j] = R[j, i] = stats.kendalltau(u[:, i], u[:, j]).statistic
    return R


def fit(family, u):
    """Parameter estimate of a bivariate copula from pseudo observations."""
    if family == "Gaussian":
        return (float(golden(lambda r: log_gauss(u, float(r)).sum(), -.99, .99)),)
    if family == "t":
        psi = np.sin(np.pi / 2 * tau_matrix(u)[0, 1])
        return float(psi), float(np.exp(golden(lambda v: log_t(u, psi, np.exp(v)).sum(), np.log(1.5), np.log(100.), 25)))
    if family == "Clayton":
        return (float(golden(lambda t: log_clayton(u, float(t)).sum(), .001, 15)),)
    if family == "Gumbel":
        return (float(golden(lambda t: log_gumbel(u, float(t)).sum(), 1.0001, 12)),)
    return fit("Gumbel", 1 - u)


def loglik(family, u, p):
    return {"Gaussian": log_gauss, "t": log_t, "Clayton": log_clayton, "Gumbel": log_gumbel, "Survival Gumbel": lambda x, q: log_gumbel(1 - x, q)}[family](u, *p)


def dependence(family, p):
    """Kendall's tau and the coefficients of lower and upper tail dependence."""
    if family in ("Gaussian", "t"):
        lam = 0. if family == "Gaussian" else 2 * stats.t.cdf(-np.sqrt((p[1] + 1) * (1 - p[0]) / (1 + p[0])), p[1] + 1)
        return 2 / np.pi * np.arcsin(p[0]), lam, lam
    if family == "Clayton":
        return p[0] / (p[0] + 2), 2 ** (-1 / p[0]), 0.
    lam = 2 - 2 ** (1 / p[0])
    return 1 - 1 / p[0], *((0., lam) if family == "Gumbel" else (lam, 0.))


# ---------------------------------------------------------------- simulation
def stable(alpha, U, E):
    """Positive stable variable with Laplace transform exp(-s^alpha) from U ~ U(0, 1) and E ~ Exp(1) (Kanter's formula)."""
    a, w = np.asarray(alpha, float), np.pi * U
    return np.exp(np.log(np.sin(a * w)) - np.log(np.sin(w)) / a + (1 - a) / a * (np.log(np.sin((1 - a) * w) + 1e-300) - np.log(E)))


def simulate(family, p, n, rng):
    """n draws from a bivariate copula."""
    if family in ("Gaussian", "t"):
        z = rng.standard_normal((n, 2))
        z[:, 1] = p[0] * z[:, 0] + np.sqrt(1 - p[0] ** 2) * z[:, 1]
        return special.ndtr(z) if family == "Gaussian" else special.stdtr(p[1], z / np.sqrt(rng.chisquare(p[1], n) / p[1])[:, None])
    if family == "Clayton":
        u, v = rng.random((2, n))
        return np.column_stack([u, (u ** -p[0] * (v ** (-p[0] / (1 + p[0])) - 1) + 1) ** (-1 / p[0])])
    if family == "Gumbel":
        m = stable(1 / p[0], rng.random(n), rng.standard_exponential(n))
        return np.clip(np.exp(-(rng.standard_exponential((n, 2)) / m[:, None]) ** (1 / p[0])), EPS, 1 - EPS)
    return 1 - simulate("Gumbel", p, n, rng)


def cdf(family, u, p, m=400):
    """Copula function; elliptical copulae by the integral of the conditional distribution on a grid."""
    if family == "Clayton":
        return ((u ** -p[0]).sum(-1) - 1) ** (-1 / p[0])
    if family == "Gumbel":
        return np.exp(-((-np.log(u)) ** p[0]).sum(-1) ** (1 / p[0]))
    if family == "Survival Gumbel":
        return u.sum(-1) - 1 + cdf("Gumbel", 1 - u, p)
    from scipy.interpolate import RectBivariateSpline
    g = (np.arange(m) + .5) / m                     # midpoints for the integration over u1
    y = np.linspace(0, 1, 101)[1:-1]
    if family == "Gaussian":
        x, q = special.ndtri(g), special.ndtri(y)
        h = special.ndtr((q[None] - p[0] * x[:, None]) / np.sqrt(1 - p[0] ** 2))
    else:
        psi, nu = p
        x, q = special.stdtrit(nu, g), special.stdtrit(nu, y)
        h = special.stdtr(nu + 1, (q[None] - psi * x[:, None]) / np.sqrt((1 - psi ** 2) * (nu + x[:, None] ** 2) / (nu + 1)))
    C = np.zeros((m + 1, 101))
    C[1:, 1:-1] = np.cumsum(h, axis=0) / m
    C[:, -1] = np.linspace(0, 1, m + 1)
    return RectBivariateSpline(np.linspace(0, 1, m + 1), np.linspace(0, 1, 101), C, kx=1, ky=1).ev(u[:, 0], u[:, 1])


def s_n(family, u, p):
    """Distance between the empirical copula and the fitted copula."""
    x, y = u[:, 0], u[:, 1]
    o = np.argsort(x)
    r = np.empty(len(x), int)
    r[np.argsort(y)] = np.arange(len(x))
    # number of points with smaller or equal coordinates, via a merge over a cumulative table in blocks
    A = np.zeros((len(x), len(x)), np.int8)
    A[np.arange(len(x)), r[o]] = 1
    cn = np.empty(len(x))
    c = np.zeros(len(x), np.int32)
    for i in range(len(x)):
        c[r[o[i]]:] += 1
        cn[o[i]] = c[r[o[i]]]
    return float(((cn / len(x) - cdf(family, u, p)) ** 2).sum())


def gof(args):
    """S_n and bootstrap p-value; nu of the t copula is kept fixed in the bootstrap."""
    family, u, p, B, seed = args
    rng, s = np.random.default_rng(seed), s_n(family, u, p)
    k = 0
    for _ in range(B):
        v = ranks(simulate(family, p, len(u), rng))
        q = (np.sin(np.pi / 2 * tau_matrix(v)[0, 1]), p[1]) if family == "t" else fit(family, v)
        k += s_n(family, v, q) >= s
    return s, (k + .5) / (B + 1)


def analyse(B=199):
    from concurrent.futures import ProcessPoolExecutor
    out, jobs = {}, []
    for k, (a, b) in PERIODS.items():
        d, X = returns(["TKA", "VOW"], a, b)
        G = [garch(x) for x in X.T]
        z = np.column_stack([(x - g[0][0]) / g[1] for x, g in zip(X.T, G)])
        u, un = ranks(z), special.ndtr((z - z.mean(0)) / z.std(0))
        out[k] = {"n": len(z), "first": str(d[0]), "last": str(d[-1]), "garch": [g[0] for g in G], "mean": z.mean(0), "sd": z.std(0), "kurt": stats.kurtosis(z, axis=0) + 3,
                  "tau": float(tau_matrix(u)[0, 1]), "z": z, "fit": {}}
        for i, f in enumerate(FAMILIES):
            p = fit(f, u)
            ll = float(loglik(f, u, p).sum())
            out[k]["fit"][f] = {"p": p, "ifm": fit(f, np.clip(un, EPS, 1 - EPS)), "dep": dependence(f, p), "aic": 2 * len(p) - 2 * ll}
            jobs.append((k, f, (f, u, p, B, 2026 + i)))
    with ProcessPoolExecutor(6) as pool:
        for (k, f, _), r in zip(jobs, pool.map(gof, [j[2] for j in jobs])):
            out[k]["fit"][f]["sn"], out[k]["fit"][f]["pv"] = r
    return out


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    out = analyse()
    r = out["A"]
    fig, ax = plt.subplots(2, 2, figsize=(5.6, 5.4), layout="constrained", sharex=True, sharey=True)
    g = np.linspace(-3.2, 3.2, 161)
    U = np.stack(np.meshgrid(special.ndtr(g), special.ndtr(g), indexing="ij"), -1)
    base = stats.norm.logpdf(g)[:, None] + stats.norm.logpdf(g)[None]
    x = special.ndtri(ranks(r["z"]))
    for a, f in zip(ax.flat, ("Gaussian", "t", "Clayton", "Gumbel")):
        p = r["fit"][f]["p"]
        a.plot(x[:, 0], x[:, 1], ".", ms=1.5, color="#9A9A9A", rasterized=True)
        a.contour(g, g, np.exp(loglik(f, U, p) + base).T, levels=[.005, .02, .05, .1, .15], colors="#0057D9", linewidths=1)
        a.set_title({"t": "$t$"}.get(f, f), fontsize=9)
        a.set(xlim=(-3.2, 3.2), ylim=(-3.2, 3.2), aspect="equal")
        a.spines[["top", "right"]].set_visible(False)
    fig.supxlabel("ThyssenKrupp", fontsize=9)
    fig.supylabel("Volkswagen", fontsize=9)
    for e in ("pdf", "png"):
        fig.savefig(OUTPUT / f"SFEstaticCop.{e}", dpi=200, transparent=True, metadata={"CreationDate": None, "ModDate": None} if e == "pdf" else {"Software": None})
    plt.close(fig)
    with (OUTPUT / "SFEstaticCop.csv").open("w", newline="") as f:
        c = csv.writer(f)
        c.writerow(["period", "copula", "parameter", "nu", "ifm_normal_margins", "tau", "lambda_L", "lambda_U", "AIC", "S_n", "p_value"])
        for k, o in out.items():
            for n, q in o["fit"].items():
                c.writerow([k, n, f"{q['p'][0]:.4f}", f"{q['p'][1]:.2f}" if len(q["p"]) > 1 else "", f"{q['ifm'][0]:.4f}", *(f"{v:.4f}" for v in q["dep"]), f"{q['aic']:.1f}", f"{q['sn']:.4f}", f"{q['pv']:.3f}"])
    for o in out.values():
        o.pop("z")
    return out


if __name__ == "__main__":
    for k, o in main().items():
        print(k, {a: b for a, b in o.items() if a != "fit"})
        for f, q in o["fit"].items():
            print("  ", f, q)
