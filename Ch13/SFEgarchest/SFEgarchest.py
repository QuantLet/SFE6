"""AR(1) models with GARCH, TGARCH and EGARCH errors for DAX and FTSE 100 returns (Section 13.2.4, Table 13.4, Figure 13.8).

Daily log returns in percent, December 2016 - November 2026 (EODHD; FTSE 100 represented by the iShares ETF). Gaussian QML with
robust (sandwich) standard errors, package arch. TGARCH is the specification of Glosten, Jagannathan and Runkle (delta = 2).
EGARCH: log s2_t = omega + beta log s2_(t-1) + gamma (|Z| - E|Z|) + theta Z, Z = Z_(t-1). In addition: GARCH-M with
g(x) = x, Ljung-Box tests of the squared standardised residuals, the news impact curves, and the tail index implied by the
GARCH(1,1) recursion, that is the root a of E[(alpha Z^2 + beta)^(a/2)] = 1, with Z drawn from the standardised residuals.

Author: Daniel Traian Pele
"""
import csv
from pathlib import Path

import numpy as np
from arch import arch_model
from arch.univariate import ARCHInMean, GARCH, Normal
from scipy.optimize import brentq
from scipy.stats import chi2

OUTPUT = Path(__file__).resolve().parent
MODELS = {"GARCH": dict(vol="GARCH", p=1, o=0, q=1), "TGARCH": dict(vol="GARCH", p=1, o=1, q=1), "EGARCH": dict(vol="EGARCH", p=1, o=1, q=1)}


def load():
    raw = {}
    with (OUTPUT / "observations.csv").open() as f:
        for r in csv.DictReader(f):
            raw.setdefault(r["series"], []).append(float(r["value"]))
    return {k: 100 * np.diff(np.log(v)) for k, v in raw.items()}


def names(model):
    """Names of the arch package -> symbols of the book."""
    if model == "EGARCH":
        return {"Const": "nu", "y[1]": "phi", "omega": "omega", "alpha[1]": "gamma", "gamma[1]": "theta", "beta[1]": "beta"}
    return {"Const": "nu", "y[1]": "phi", "omega": "omega", "alpha[1]": "alpha", "gamma[1]": "alpham", "beta[1]": "beta"}


def ljung_box(x, m):
    z, n = x - x.mean(), len(x)
    r = np.array([z[k:] @ z[:-k] for k in range(1, m + 1)]) / (z @ z)
    q = n * (n + 2) * np.sum(r ** 2 / (n - np.arange(1, m + 1)))
    return float(q), float(chi2.sf(q, m))


def tail_index(alpha, beta, z):
    f = lambda a: np.mean((alpha * z ** 2 + beta) ** (a / 2)) - 1
    return float(brentq(f, .5, 60))


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    gm = {"Const": "nu", "kappa": "lambda", "omega": "omega", "alpha[1]": "alpha", "beta[1]": "beta"}
    out = {}
    for s, y in load().items():
        for m, spec in MODELS.items():
            r = arch_model(y, mean="AR", lags=1, dist="normal", rescale=False, **spec).fit(disp="off", cov_type="robust", options={"ftol": 1e-10, "maxiter": 500})
            assert r.convergence_flag == 0
            key = names(m)
            z = np.asarray(r.std_resid)[1:]
            out[s, m] = {"par": {key[k]: float(v) for k, v in r.params.items()}, "se": {key[k]: float(v) for k, v in r.std_err.items()},
                         "cov": {(key[i], key[j]): float(r.param_cov.loc[i, j]) for i in r.params.index for j in r.params.index},
                         "loglik": float(r.loglikelihood), "bic": float(r.bic), "lb_raw": ljung_box((y - y.mean()) ** 2, 10), "lb": ljung_box(z ** 2, 10),
                         "zkurt": float(np.mean((z - z.mean()) ** 4) / z.var() ** 2)}
            if m == "GARCH":
                p = out[s, m]["par"]
                out[s, m]["tail"] = tail_index(p["alpha"], p["beta"], z / np.sqrt(np.mean(z ** 2)))
                g = np.random.default_rng(2026).standard_normal(10 ** 6)
                out[s, m]["tail_normal"] = tail_index(p["alpha"], p["beta"], g)
        r = ARCHInMean(y, form="var", volatility=GARCH(1, 0, 1), distribution=Normal(), rescale=False).fit(disp="off", cov_type="robust")
        out[s, "GARCH-M"] = {"par": {gm[k]: float(v) for k, v in r.params.items()}, "se": {gm[k]: float(v) for k, v in r.std_err.items()},
                             "loglik": float(r.loglikelihood)}
    with (OUTPUT / "SFEgarchest.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["series", "model", "parameter", "estimate", "robust_se", "loglik"])
        for (s, m), r in out.items():
            w.writerows([s, m, k, round(v, 8), round(r["se"][k], 8), round(r["loglik"], 4)] for k, v in r["par"].items())

    # news impact curves: variance of the next day as a function of the shock, given sigma_t = 1 %
    x = np.linspace(-4, 4, 401)
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.7), sharey=True, layout="constrained")
    for ax, s in zip(axes, ("DAX", "FTSE 100")):
        ax.spines[["top", "right"]].set_visible(False)
        g, t, e = (out[s, m]["par"] for m in MODELS)
        curves = {"GARCH": g["omega"] + g["beta"] + g["alpha"] * x ** 2,
                  "TGARCH": t["omega"] + t["beta"] + (t["alpha"] + t["alpham"] * (x < 0)) * x ** 2,
                  "EGARCH": np.exp(e["omega"] + e["gamma"] * (abs(x) - np.sqrt(2 / np.pi)) + e["theta"] * x)}
        for (m, v), c, ls in zip(curves.items(), ("#0057D9", "#E84A00", "#BA007C"), ("-", "-", "--")):
            ax.plot(x, np.sqrt(v), color=c, ls=ls, lw=1.3, label=m)
        out[s, "news"] = {m: (float(np.sqrt(np.interp(-3, x, v))), float(np.sqrt(np.interp(3, x, v)))) for m, v in curves.items()}
        ax.set(title=s, xlabel=r"Shock $\varepsilon_t$ in %")
    axes[0].set_ylabel(r"$\sigma_{t+1}$ in %")
    axes[1].legend(frameon=False, fontsize=8)
    fig.savefig(OUTPUT / "SFEgarchest.pdf", transparent=True, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(OUTPUT / "SFEgarchest.png", dpi=180, transparent=True)
    plt.close(fig)
    return out


if __name__ == "__main__":
    for k, r in main().items():
        if k[1] == "news":
            print(k, r)
            continue
        print(k, {p: (round(v, 4), round(v / r["se"][p], 2)) for p, v in r["par"].items()}, round(r["loglik"], 2),
              {j: r[j] for j in ("bic", "lb_raw", "lb", "zkurt", "tail", "tail_normal") if j in r})
