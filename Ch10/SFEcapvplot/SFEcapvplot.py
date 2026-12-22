"""Calibration of the instantaneous volatility of the LIBOR market model (Table 10.5, Figure 10.5).

Free quotes of caplet volatilities are not available, so the volatilities are estimated from the US Treasury curve.
Data: daily Svensson parameters of the Gurkaynak-Sack-Wright zero-coupon curve (Federal Reserve, feds200628),
27 August 2025 to 27 August 2026 (251 days). From them, for every day, the simple one-year forward rate
F(t, t+u, t+u+1) = P(u)/P(u+1) - 1 with residual time u = 0, 0.25, ..., 20 years, P(m) = exp{-y(m) m}.
Historical instantaneous volatility v(u): standard deviation of the daily log changes of F at fixed u, times sqrt(252).
Under the time-homogeneous LMM, a caplet expiring at t_n has the Black volatility
    sigma_n^2 t_n = int_0^{t_n} v(u)^2 du        (trapezoidal rule), t_n = 1, ..., 20,
the historical counterpart of the market caplet volatility.
Step 1: f(u) = (a + b u) exp(-c u) + d is fitted by least squares to the total variances sigma_n^2 t_n,
    subject to a + d > 0, c > 0, d > 0.
Step 2: k_n^2 = sigma_n^2 t_n / int_0^{t_n} f(u)^2 du makes every caplet volatility exact.

Author: Daniel Traian Pele
"""
import csv
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.optimize import least_squares

OUTPUT = Path(__file__).resolve().parent
U = np.arange(0, 20.0001, .25)
T = np.arange(1, 21)


def svensson(m, b0, b1, b2, b3, t1, t2):
    x1, x2 = m / t1, m / t2
    g1, g2 = (1 - np.exp(-x1)) / x1, (1 - np.exp(-x2)) / x2
    return (b0 + b1 * g1 + b2 * (g1 - np.exp(-x1)) + b3 * (g2 - np.exp(-x2))) / 100


def forwards(params):
    m0 = np.maximum(U, 1e-8)
    p0, p1 = np.exp(-svensson(m0, *params) * m0), np.exp(-svensson(U + 1, *params) * (U + 1))
    return p0 / p1 - 1


def f(u, p):
    a, b, c, d = p
    return (a + b * u) * np.exp(-c * u) + d


def total_var(t, p):
    return quad(lambda u: f(u, p) ** 2, 0, t, epsabs=1e-13, epsrel=1e-12)[0]


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    with (OUTPUT / "observations.csv").open() as fo:
        rows = list(csv.DictReader(fo))
    F = np.array([forwards([float(r[k]) for k in ("BETA0", "BETA1", "BETA2", "BETA3", "TAU1", "TAU2")]) for r in rows])
    v = np.std(np.diff(np.log(F), axis=0), axis=0, ddof=1) * np.sqrt(252)
    cum = np.concatenate([[0], np.cumsum((v[1:] ** 2 + v[:-1] ** 2) / 2 * np.diff(U))])
    target = np.interp(T, U, cum)
    vol = np.sqrt(target / T)

    def resid(q):
        a, b, logc, logd = q
        p = (a, b, np.exp(logc), np.exp(logd))
        return np.array([total_var(ti, p) for ti in T]) - target
    best = None
    for start in ([.05, .1, np.log(.5), np.log(.12)], [-.05, .3, np.log(1.), np.log(.15)], [.1, .0, np.log(.3), np.log(.1)]):
        res = least_squares(resid, start, xtol=1e-14, ftol=1e-14, gtol=1e-14, max_nfev=20000)
        if best is None or res.cost < best.cost:
            best = res
    a, b, logc, logd = best.x
    p = (a, b, np.exp(logc), np.exp(logd))
    model = np.sqrt(np.array([total_var(ti, p) for ti in T]) / T)
    k = vol / model
    with (OUTPUT / "SFEcapvplot.csv").open("w", newline="") as fo:
        w = csv.writer(fo)
        w.writerow(["residual_time_u", "forward_on_20260827", "historical_inst_vol"])
        for row in zip(U, F[-1], v):
            w.writerow([round(x, 6) for x in row])
        w.writerow([])
        w.writerow(["caplet_expiry", "historical_caplet_vol", "model_vol_time_homogeneous", "k_n"])
        for row in zip(T, vol, model, k):
            w.writerow([round(float(x), 6) for x in row])
        w.writerow([])
        w.writerow(["a", "b", "c", "d"])
        w.writerow([round(x, 6) for x in p])
    fig, ax = plt.subplots(figsize=(5.5, 3.2), layout="constrained")
    ax.spines[["top", "right"]].set_visible(False)
    ax.plot(U, 100 * v, "o", color="#BA007C", ms=2.5, label="Historical volatility of $F(t,t+u,t+u+1)$")
    ax.plot(T, 100 * vol, "s", color="#0057D9", ms=3.5, label="Caplet volatility $\\sigma_n$ (historical)")
    tt = np.linspace(.5, 20, 100)
    ax.plot(tt, 100 * np.sqrt(np.array([total_var(x, p) for x in tt]) / tt), "--", color="#0057D9", lw=1.1,
            label="Time-homogeneous part, $k_n=1$")
    uu = np.linspace(0, 20, 200)
    ax.plot(uu, 100 * f(uu, p), color="#E84A00", lw=1.2, label="Instantaneous volatility $f(u)$")
    ax.set_xlabel("Residual time $u$ / caplet expiry $t_n$ (years)")
    ax.set_ylabel("Volatility (%)")
    ax.set_xlim(0, 20.5)
    fig.legend(loc="outside lower center", ncols=2, frameon=False, fontsize=7.5)
    fig.savefig(OUTPUT / "SFEcapvplot.pdf", transparent=True, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(OUTPUT / "SFEcapvplot.png", dpi=180, transparent=True)
    plt.close(fig)
    return {"a": p[0], "b": p[1], "c": p[2], "d": p[3], "k_min": float(k.min()), "k_max": float(k.max()),
            "rmse": float(np.sqrt(np.mean((model - vol) ** 2))), "n": len(T), "days": len(rows),
            "v_max": float(v.max()), "u_max": float(U[v.argmax()]), "v0": float(v[0]), "v20": float(v[-1]),
            "vol1": float(vol[0]), "vol20": float(vol[-1])}


if __name__ == "__main__":
    for kk, val in main().items():
        print(kk, val)
