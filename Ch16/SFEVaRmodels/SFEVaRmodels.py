"""Backtest of six models for Value at Risk and expected shortfall on three portfolios (Section 16.4.4, Table 16.5, Figure 16.5).

Portfolios: US Treasury bonds, five German stocks, bitcoin (see SFEVaRbank). Models: RMA (250 days) and EMA (0.94) with normal
quantiles, historical simulation (HS, 500 days), GARCH(1,1) with normal and standardised t innovations, and filtered historical
simulation (FHS) with the empirical quantiles of the GARCH-t residuals. The GARCH parameters are estimated every 20 days from the
last 2000 days (at least 500). Mean returns are set to zero. All forecasts are one day ahead and use past data only.

Author: Daniel Traian Pele
"""
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from arch.univariate import GARCH, Normal, StudentsT, ZeroMean
from scipy import stats

OUTPUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUTPUT.parent / "SFEVaRbank"))
from SFEVaRbank import ema, portfolios, rma  # noqa: E402

START, WINDOW, STEP, A1, A2 = 500, 2000, 20, .01, .025
MODELS = ("RMA", "EMA", "HS", "GARCH-N", "GARCH-t", "FHS")


def tail(z, a):
    """Empirical a-quantile and mean of the values that do not exceed it."""
    s = np.sort(z)
    k = int(np.ceil(a * len(s)))
    return s[k - 1], s[:k].mean()


def t_tail(nu, a):
    """Quantile and expected shortfall of the t distribution with unit variance."""
    q, c = stats.t.ppf(a, nu), np.sqrt((nu - 2) / nu)
    return c * q, -c * stats.t.pdf(q, nu) * (nu + q * q) / (nu - 1) / a


def variance(L, p, start):
    s = np.empty(len(L) + 1)
    s[0] = start
    for i, x in enumerate(L * L):
        s[i + 1] = p[0] + p[1] * x + p[2] * s[i]
    return s


def forecasts(L):
    """Array (model, day, [VaR 1%, VaR 2.5%, ES 2.5%, sigma]) in units of the returns; negative numbers are losses."""
    T, out = len(L), np.full((6, len(L), 4), np.nan)
    n1, n2 = stats.norm.ppf([A1, A2])
    e2 = -stats.norm.pdf(n2) / A2
    for m, s in ((0, rma(L[:, None], np.ones(1))), (1, ema(L[:, None], np.ones(1)))):
        out[m] = np.outer(s, [n1, n2, e2, 1])
    for t in range(START, T):
        w = L[t - 500:t]
        out[2, t] = tail(w, A1)[0], *tail(w, A2), w.std()
    for t in range(START, T, STEP):
        w = L[max(0, t - WINDOW):t]
        b = min(t + STEP, T)
        for m, dist in ((3, Normal()), (4, StudentsT())):
            r = ZeroMean(w, volatility=GARCH(1, 0, 1), distribution=dist, rescale=False).fit(disp="off", show_warning=False)
            p = np.asarray(r.params)
            full = np.concatenate([w, L[t:b]])
            v = np.sqrt(variance(full, p, w.var()))
            s = v[len(w):len(w) + b - t]
            q = (n1, n2, e2) if m == 3 else (t_tail(p[3], A1)[0], *t_tail(p[3], A2))
            out[m, t:b] = np.outer(s, [*q, 1])
        z = w / v[:len(w)]
        out[5, t:b] = np.outer(s, [tail(z, A1)[0], *tail(z, A2), 1])
    return out[:, START:]


def xlog(n, p):
    return n * np.log(p) if n > 0 else 0.


def lr_tests(hit, a):
    """Likelihood ratio statistics of unconditional coverage and of independence."""
    n, N = len(hit), int(hit.sum())
    uc = 2 * (xlog(N, N / n) + xlog(n - N, 1 - N / n) - xlog(N, a) - xlog(n - N, 1 - a))
    h = hit.astype(int)
    n00, n01, n10, n11 = (int(((h[:-1] == i) & (h[1:] == j)).sum()) for i in (0, 1) for j in (0, 1))
    p0, p1, p = n01 / (n00 + n01), n11 / max(n10 + n11, 1), (n01 + n11) / (n - 1)
    ind = 2 * (xlog(n00, 1 - p0) + xlog(n01, p0) + xlog(n10, 1 - p1) + xlog(n11, p1) - xlog(n00 + n10, 1 - p) - xlog(n01 + n11, p))
    return uc, ind, n11


def fz_loss(y, v, e, a=A2):
    """Loss function of Patton, Ziegel and Chen (2019) for the pair (VaR, ES)."""
    return (y <= v) * (y - v) / (a * e) + v / e + np.log(-e) - 1


def hac_t(x):
    n = len(x)
    z, lags = x - x.mean(), int(4 * (n / 100) ** (2 / 9))
    v = (z @ z + 2 * sum((1 - k / (lags + 1)) * (z[k:] @ z[:-k]) for k in range(1, lags + 1))) / n
    return x.mean() / np.sqrt(v / n)


def evaluate(item):
    name, (d, Y, w) = item
    L = 100 * Y @ w / w.sum()
    F, y, dates = forecasts(L), L[START:], d[START:]
    res, loss = {}, {}
    for m, f in zip(MODELS, F):
        hit1, hit2 = y < f[:, 0], y < f[:, 1]
        uc, ind, n11 = lr_tests(hit1, A1)
        r = ((f[:, 2] - y) / f[:, 3])[hit2]
        loss[m] = fz_loss(y, f[:, 1], f[:, 2])
        res[m] = {"n": len(y), "hits": int(hit1.sum()), "p_uc": float(stats.chi2.sf(uc, 1)), "p_ind": float(stats.chi2.sf(ind, 1)), "p_cc": float(stats.chi2.sf(uc + ind, 2)), "n11": n11,
                  "hits25": int(hit2.sum()), "es": float(r.mean() / r.std(ddof=1) * np.sqrt(len(r))), "fz": float(loss[m].mean()), "mean_es": float(-f[:, 2].mean())}
    for m in MODELS:
        res[m]["dm"] = 0. if m == "EMA" else float(hac_t(loss[m] - loss["EMA"]))
    return name, res, dates, y, F


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    with ProcessPoolExecutor(3) as pool:
        out = {n: (r, d, y, F) for n, r, d, y, F in pool.map(evaluate, portfolios().items())}
    r, d, y, F = out["stocks"]
    k = (d >= "2020-01-01") & (d <= "2020-12-31")
    fig, ax = plt.subplots(figsize=(5.5, 3), layout="constrained")
    t = d.astype("datetime64[D]")
    ax.plot(t[k], y[k], ".", color="#9A9A9A", ms=3)
    for m, col, ls in (("HS", "#0057D9", "--"), ("EMA", "#E84A00", "-"), ("FHS", "#BA007C", "-.")):
        ax.plot(t[k], F[MODELS.index(m)][k, 0], ls, color=col, lw=1.1, label=m)
    ax.set_ylabel("P/L in % of the exposure")
    ax.legend(frameon=False, loc="lower right", ncols=3)
    ax.spines[["top", "right"]].set_visible(False)
    for e in ("pdf", "png"):
        fig.savefig(OUTPUT / f"SFEVaRmodels.{e}", dpi=200, transparent=True, metadata={"CreationDate": None, "ModDate": None} if e == "pdf" else {"Software": None})
    plt.close(fig)
    with (OUTPUT / "SFEVaRmodels.csv").open("w", newline="") as f:
        c = csv.writer(f)
        keys = list(next(iter(out.values()))[0]["RMA"])
        c.writerow(["portfolio", "model", *keys])
        c.writerows([n, m, *(f"{v:.6g}" for v in q.values())] for n, o in out.items() for m, q in o[0].items())
    res = {n: o[0] for n, o in out.items()}
    q = (d >= "2020-02-24") & (d <= "2020-04-30")
    res["covid"] = {m: int((y[q] < F[i][q, 0]).sum()) for i, m in enumerate(MODELS)} | {"n": int(q.sum())}
    res["first"], res["last"] = {n: str(o[1][0]) for n, o in out.items()}, {n: str(o[1][-1]) for n, o in out.items()}
    return res


if __name__ == "__main__":
    for k, v in main().items():
        print(k)
        for a, b in v.items():
            print("  ", a, {i: round(j, 3) for i, j in b.items()} if isinstance(b, dict) else b)
