"""Order selection and diagnostics of ARMA(p,q) models for DAX returns and the log VIX (Section 12.11, Table 12.3, Figure 12.9).

DAX: daily log returns in percent, 1 December 2016 - 30 November 2026 (EODHD). VIX: log of the daily closing level,
30 December 2016 - 25 November 2026 (FRED, VIXCLS). ARMA(p,q) with constant, p, q = 0, ..., 3, exact Gaussian ML
(state space form, statsmodels). AIC = -2 log L + 2k and BIC = -2 log L + k log n with k = p + q + 2. Residuals are tested with
the Ljung-Box statistic and its version robust to conditional heteroscedasticity (see SFEportmanteau).

Author: Daniel Traian Pele
"""
import csv
import os
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
from scipy.stats import chi2
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller

OUTPUT = Path(__file__).resolve().parent
PMAX, M, LAGS, LATE = 3, 20, 40, 1000


def load():
    raw = {"DAX": [], "VIX": []}
    with (OUTPUT / "observations.csv").open() as f:
        for r in csv.DictReader(f):
            raw[r["series"]].append(float(r["value"]))
    return {"DAX": 100 * np.diff(np.log(raw["DAX"])), "VIX": np.log(raw["VIX"])}


def fit_all(task):
    """Fit all orders; each one also starts from the smaller models padded with zeros, so that nested likelihoods are ordered."""
    name, x = task
    best = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for p in range(PMAX + 1):
            for q in range(PMAX + 1):
                model = ARIMA(x, order=(p, 0, q), trend="c")
                starts = [None]
                if p:
                    b = best[p - 1, q].params
                    starts.append(np.r_[b[:p], 0., b[p:]])
                if q:
                    b = best[p, q - 1].params
                    starts.append(np.r_[b[:-1], 0., b[-1]])
                for start in starts:
                    r = model.fit(start_params=start, method_kwargs={"maxiter": 500})
                    if (p, q) not in best or r.llf > best[p, q].llf:
                        best[p, q] = r
    return name, {o: (float(r.llf), np.asarray(r.params), np.asarray(r.bse), np.asarray(r.resid),
                      bool(r.mle_retvals["converged"])) for o, r in best.items()}


def roots(params, p, q):
    """Roots of alpha(z) and beta(z)."""
    ar, ma = params[1:1 + p], params[1 + p:1 + p + q]
    return np.sort_complex(np.roots(np.r_[1., -ar][::-1])), np.sort_complex(np.roots(np.r_[1., ma][::-1]))


def sample_acf(x, lags):
    z = x - x.mean()
    return np.array([z[k:] @ z[:len(z) - k] for k in range(1, lags + 1)]) / (z @ z)


def portmanteau(e, m, k):
    n, z = len(e), e - e.mean()
    r2 = sample_acf(e, m) ** 2
    j = np.arange(1, m + 1)
    q = n * (n + 2) * np.sum(r2 / (n - j))
    robust = sum(r2[i - 1] * np.sum(z * z) ** 2 / np.sum(z[i:] ** 2 * z[:-i] ** 2) for i in j)
    return {"Q": float(q), "p": float(chi2.sf(q, m - k)), "Qr": float(robust), "pr": float(chi2.sf(robust, m - k))}


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    data = load()
    samples = dict(data, LATE=data["DAX"][LATE:])  # DAX after the first estimation window of SFEarimaForecast
    with ProcessPoolExecutor(max_workers=3) as pool:
        fits = {(s, *o): f for s, r in pool.map(fit_all, samples.items()) for o, f in r.items()}
    out, rows = {}, []
    for s, x in samples.items():
        n = len(x)
        ic = {}
        for (name, p, q), (llf, *_rest, ok) in fits.items():
            if name == s:
                k = p + q + 2
                ic[p, q] = (-2 * llf + 2 * k, -2 * llf + k * np.log(n))
                rows.append([s, p, q, round(llf, 4), round(ic[p, q][0], 3), round(ic[p, q][1], 3), ok])
        aic, bic = min(ic, key=lambda o: ic[o][0]), min(ic, key=lambda o: ic[o][1])
        out[s] = {"n": n, "ic": ic, "aic": aic, "bic": bic, "adf_p": float(adfuller(x, regression="c", autolag="BIC")[1]),
                  "acf": sample_acf(x, LAGS), "wn": portmanteau(x, M, 0),
                  "models": {o: {"params": fits[s, *o][1], "se": fits[s, *o][2], "acf": sample_acf(fits[s, *o][3], LAGS),
                                 "acf2": sample_acf(fits[s, *o][3] ** 2, LAGS), "test": portmanteau(fits[s, *o][3], M, sum(o)),
                                 "converged": fits[s, *o][4], "roots": roots(fits[s, *o][1], *o)} for o in {aic, bic, (0, 0), (1, 0), (1, 1)}}}
    with (OUTPUT / "SFEarimaFit.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["series", "p", "q", "loglik", "aic", "bic", "converged"])
        w.writerows(rows)

    k = np.arange(1, LAGS + 1)
    fig, axes = plt.subplots(2, 2, figsize=(5.5, 4.2), sharex=True, layout="constrained")
    v = out["VIX"]
    panels = [(out["DAX"]["acf"], "DAX log returns", out["DAX"]["n"]), (v["acf"], "log VIX", v["n"]),
              (v["models"][v["bic"]]["acf"], "log VIX: ARMA({},{}) residuals".format(*v["bic"]), v["n"]),
              (v["models"][v["bic"]]["acf2"], "log VIX: squared residuals", v["n"])]
    for ax, (a, title, n) in zip(axes.flat, panels):
        ax.spines[["top", "right"]].set_visible(False)
        ax.axhline(0, color="black", lw=.5)
        for sign in (-1, 1):
            ax.axhline(sign * 1.96 / n ** .5, color="gray", lw=.6, ls="--")
        ax.vlines(k, 0, a, color="#0057D9", lw=1.4)
        ax.set_title(title, fontsize=9)
        ax.set_ylim((-.05, 1.02) if title == "log VIX" else (-.2, .3))
    for ax in axes[-1]:
        ax.set_xlabel(r"Lag $\tau$")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$\hat\rho_\tau$")
    fig.savefig(OUTPUT / "SFEarimaFit.pdf", transparent=True, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(OUTPUT / "SFEarimaFit.png", dpi=180, transparent=True)
    plt.close(fig)
    return out


if __name__ == "__main__":
    for s, r in main().items():
        print(s, r["n"], "AIC", r["aic"], "BIC", r["bic"], "ADF p", r["adf_p"], "white noise", r["wn"])
        print({o: tuple(round(float(z), 1) for z in c) for o, c in r["ic"].items()})
        for o, m in r["models"].items():
            print("  ", o, np.round(m["params"], 4), np.round(m["se"], 4), m["test"], m["converged"], "acf2_1", round(float(m["acf2"][0]), 3), [np.round(z, 3) for z in m["roots"]])
