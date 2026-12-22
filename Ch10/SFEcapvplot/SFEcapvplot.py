"""Calibration of the instantaneous volatility of the LIBOR market model to caplet volatilities (Table 10.5, Figure 10.5).

Data: Black implied volatilities of LIBOR caplets with maturities of 1 to 20 years (cap.txt of the QuantLet
SFEcapvplot of the earlier editions; first column maturity t_n in years, second column volatility in percent; the third
column is not used). The quotes are those of 13 August 2002 given in that QuantLet.
Step 1: the time-homogeneous part f(u) = (a + b u) exp(-c u) + d is fitted by least squares to the total variances,
    min sum_n {sigma_n^2 t_n - int_0^{t_n} f(t_n - s)^2 ds}^2,  subject to a + d > 0, c > 0, d > 0.
Step 2: k_n^2 = sigma_n^2 t_n / int_0^{t_n} f(t_n - s)^2 ds makes every caplet volatility exact.
Figure: market volatilities and the root mean square volatility of the time-homogeneous part, sqrt(int f^2 / t_n).

Author: Daniel Traian Pele
"""
import csv
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.optimize import least_squares

OUTPUT = Path(__file__).resolve().parent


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
    data = np.loadtxt(OUTPUT / "cap.txt")
    t, vol = data[:, 0], data[:, 1] / 100
    target = vol ** 2 * t

    def resid(q):
        a, b, logc, logd = q
        p = (a, b, np.exp(logc), np.exp(logd))
        return np.array([total_var(ti, p) for ti in t]) - target
    best = None
    for start in ([.05, .1, np.log(.5), np.log(.12)], [-.05, .3, np.log(1.), np.log(.15)], [.1, .0, np.log(.3), np.log(.1)]):
        res = least_squares(resid, start, xtol=1e-14, ftol=1e-14, gtol=1e-14, max_nfev=20000)
        if best is None or res.cost < best.cost:
            best = res
    a, b, logc, logd = best.x
    p = (a, b, np.exp(logc), np.exp(logd))
    model = np.sqrt(np.array([total_var(ti, p) for ti in t]) / t)
    k = vol / model
    with (OUTPUT / "SFEcapvplot.csv").open("w", newline="") as fo:
        w = csv.writer(fo)
        w.writerow(["maturity", "black_vol", "model_vol_time_homogeneous", "k_n"])
        for row in zip(t, vol, model, k):
            w.writerow([round(x, 6) for x in row])
        w.writerow([])
        w.writerow(["a", "b", "c", "d"])
        w.writerow([round(x, 6) for x in p])
    fig, ax = plt.subplots(figsize=(5.5, 3.2), layout="constrained")
    ax.spines[["top", "right"]].set_visible(False)
    ax.plot(t, 100 * vol, "o-", color="#BA007C", lw=1.1, ms=3.5, label="Black caplet volatility (market)")
    ax.plot(t, 100 * model, "s--", color="#0057D9", lw=1.1, ms=3, label="Time-homogeneous part, $k_n=1$")
    u = np.linspace(0, 20, 200)
    ax.plot(u, 100 * f(u, p), color="#E84A00", lw=1.1, label="Instantaneous volatility $f(t_n-t)$")
    ax.set_xlabel("Maturity $t_n$ (years)")
    ax.set_ylabel("Volatility (%)")
    ax.set_xlim(0, 20.5)
    fig.legend(loc="outside lower center", ncols=2, frameon=False, fontsize=7.5)
    fig.savefig(OUTPUT / "SFEcapvplot.pdf", transparent=True, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(OUTPUT / "SFEcapvplot.png", dpi=180, transparent=True)
    plt.close(fig)
    return {"a": p[0], "b": p[1], "c": p[2], "d": p[3], "k_min": float(k.min()), "k_max": float(k.max()),
            "rmse": float(np.sqrt(np.mean((model - vol) ** 2))), "n": len(t)}


if __name__ == "__main__":
    for kk, v in main().items():
        print(kk, v)
