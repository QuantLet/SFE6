"""Maximum Loss over an ellipse of two principal components (Section 20.4, Figure 20.6, Table 20.6).

Components of the daily changes of the logs of the volatility indices of the S&P 500, 2011-2026; volatilities of 30 November 2026.
Portfolios are given by their vega (profit per volatility point) for 30, 93, 184 and 365 days.

Author: Daniel Traian Pele
"""
import sys
from pathlib import Path

import numpy as np

OUTPUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUTPUT.parent / "SFEVolaPCA"))
from scipy.stats import chi2, norm  # noqa: E402

from SFEVolaPCA import BLUE, DAYS, GREY, PINK, RED, pca, pyplot, save, vix, write  # noqa: E402

ALPHA = .99
PORTFOLIOS = {"parallel": (0, 1, 1, 1, 1), "calendar": (0, 1, 0, 0, -1), "butterfly": (0, 1, -2, 1, 0)}


def ml(b, lam, alpha=ALPHA):
    """Maximum Loss of the linear portfolio b'y over the ellipsoid with probability alpha, and the losing point."""
    s = np.sqrt((b ** 2 * lam).sum())
    c = np.sqrt(chi2.ppf(alpha, len(b)))
    return c * s, -c * lam * b / s


def main():
    plt = pyplot()
    _, x, _, _ = vix()
    lam, g = pca(np.diff(np.log(x), axis=0))
    level = x[-1]
    out, rows = {"level": level, "sd": np.sqrt(lam), "factor": {k: float(np.sqrt(chi2.ppf(ALPHA, k)) / norm.ppf(ALPHA)) for k in range(1, 9)}}, []
    for name, a in PORTFOLIOS.items():
        b = g.T @ (np.array(a) * level)
        v = b ** 2 * lam
        o = {"share": 100 * np.cumsum(v) / v.sum(), "var": norm.ppf(ALPHA) * np.sqrt(np.cumsum(v)), "ml": np.array([ml(b[:k], lam[:k])[0] for k in range(1, 6)])}
        out[name] = o
        rows += [(name, k + 1, float(o["share"][k]), float(o["var"][k]), float(o["ml"][k])) for k in range(5)]
    write(OUTPUT / "SFEmaxLoss.csv", ["portfolio", "components", "share_of_variance_pct", "var", "maximum_loss"], rows)
    # nonlinear portfolio: is the profit additive in the two components?
    from scipy.stats import norm as N
    tau, F = DAYS / 365, 100.
    def value(s):                                                          # sold strangles 80/120 for 93 days, bought at-the-money straddles for 365 days
        def otm(K, t, s, call):
            q = s * np.sqrt(t)
            d = np.log(F / K) / q + q / 2
            return F * N.cdf(d) - K * N.cdf(d - q) if call else K * N.cdf(q - d) - F * N.cdf(-d)
        return -10 * (otm(80, tau[2], s[2], False) + otm(120, tau[2], s[2], True)) + otm(100, tau[4], s[4], True) + otm(100, tau[4], s[4], False)
    y = np.array([3.0, 1.5]) * np.sqrt(lam[:2])
    s0 = level / 100
    f = lambda y1, y2: value(s0 * np.exp(g[:, 0] * y1 + g[:, 1] * y2)) - value(s0)
    out["additive"] = {"both": f(*y), "sum": f(y[0], 0) + f(0, y[1]), "linear": None}
    # figure
    fig, ax = plt.subplots(1, 2, figsize=(6.4, 3.0), layout="constrained")
    t = np.linspace(0, 2 * np.pi, 400)
    r = np.sqrt(chi2.ppf(ALPHA, 2))
    d = np.diff(np.log(x), axis=0)
    z = (d - d.mean(axis=0)) @ g[:, :2]
    out["outside"] = float(100 * ((z ** 2 / lam[:2]).sum(axis=1) > r ** 2).mean())
    for a, name, c in ((ax[0], "calendar", RED), (ax[1], "butterfly", PINK)):
        b = (g.T @ (np.array(PORTFOLIOS[name]) * level))[:2]
        m, p = ml(b, lam[:2])
        a.plot(z[:, 0], z[:, 1], ".", ms=1.5, color=GREY, alpha=.5)
        a.plot(r * np.sqrt(lam[0]) * np.cos(t), r * np.sqrt(lam[1]) * np.sin(t), color=BLUE, lw=1.3)
        u, w = np.meshgrid(np.linspace(-.75, .75, 60), np.linspace(-.25, .25, 60))
        h = a.contour(u, w, b[0] * u + b[1] * w, levels=sorted((-m, -m / 2, 0, m / 2, m)), colors=c, linewidths=.8, linestyles="--")
        a.clabel(h, fmt="%.1f", fontsize=7)
        a.plot(*p, "o", color=c, ms=5)
        a.set(title=name, xlabel="first component", xlim=(-.75, .75), ylim=(-.25, .25))
    ax[0].set(ylabel="second component")
    save(fig, OUTPUT / "SFEmaxLoss")
    return out


if __name__ == "__main__":
    for k, v in main().items():
        print(k, v)
