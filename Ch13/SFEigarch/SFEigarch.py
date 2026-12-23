"""IGARCH effect and long-horizon variance forecasts for the DAX, 2005-2026 (Section 13.3.1, Figure 13.9).

Daily DAX log returns in percent, December 2005 - November 2026 (EODHD). GARCH(1,1) without mean, Gaussian QML, re-estimated
every 50 days on a moving window of 2000 returns and on all past returns. Benchmark (BM): mean of the last 250 squared returns.
MSE(p) = sum over t of {sum_{i<=p} r_{t+i}^2 - forecast of the variance of the next p returns}^2, forecasts every day,
p = 1, ..., 250; also without the origins whose 250-day target or benchmark contains March 2020. Last part: GARCH(1,1) fitted to independent normal returns whose standard deviation jumps from 1 to 2 in the
middle of the sample (n = 2000, 500 replications).

Author: Daniel Traian Pele
"""
import csv
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
from arch import arch_model
from scipy.signal import lfilter

OUTPUT = Path(__file__).resolve().parent
WINDOW, STEP, PMAX, YEAR, REP, SEED = 2000, 50, 250, 250, 500, 2026


def load():
    with (OUTPUT / "observations.csv").open() as f:
        rows = [(r["date"], float(r["value"])) for r in csv.DictReader(f)]
    return np.array([d for d, _ in rows[1:]], dtype="datetime64[D]"), 100 * np.diff(np.log([x for _, x in rows]))


def fit(y):
    r = arch_model(y, mean="Zero", vol="GARCH", p=1, q=1, dist="normal", rescale=False).fit(disp="off", show_warning=False, cov_type="robust")
    c = np.asarray(r.param_cov)
    return (*map(float, r.params), float(np.sqrt(c[1, 1] + c[2, 2] + 2 * c[1, 2])))


def broken(i):
    rng = np.random.default_rng([SEED, i])
    y = rng.standard_normal(2000) * np.repeat([1., 2.], 1000)
    return sum(fit(y)[1:3]), sum(fit(y[:1000])[1:3])


def variance_path(y, w, a, b, start):
    """s2_1, ..., s2_{n+1} of the GARCH(1,1) recursion."""
    return np.r_[start, lfilter([1.], [1., -b], w + a * y ** 2, zi=[b * start])[0]]


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    d, y = load()
    n = len(y)
    origins = np.arange(WINDOW, n, STEP)
    tasks = [y[o - WINDOW:o] for o in origins] + [y[:o] for o in origins] + [y]
    with ProcessPoolExecutor(max_workers=4) as pool:
        est = np.array(list(pool.map(fit, tasks, chunksize=8)))
        sim = np.array(list(pool.map(broken, range(REP), chunksize=20)))
    roll, grow, full = est[:len(origins)], est[len(origins):-1], est[-1]
    cum = np.r_[0., np.cumsum(y ** 2)]
    last = n - PMAX  # forecasts at the end of days WINDOW, ..., last (number of returns known)
    p = np.arange(1, PMAX + 1)
    crash = np.flatnonzero((d >= np.datetime64("2020-02-20")) & (d < np.datetime64("2020-05-01")))
    calm = lambda t: (t + PMAX <= crash[0]) | (t - YEAR > crash[-1])
    err = {k: np.zeros(PMAX) for k in ("roll", "grow", "bm", "roll_calm", "bm_calm")}
    for name, table in (("roll", roll), ("grow", grow)):
        for o, (w, a, b, _) in zip(origins, table):
            known = np.arange(o, min(o + STEP, last + 1))
            if not len(known):
                continue
            s_next = variance_path(y, w, a, b, np.mean(y[:YEAR] ** 2))[known]  # sigma^2_{t+1} given the first t returns
            c, u = a + b, w / max(1 - a - b, 1e-6)
            geo = (1 - c ** p) / max(1 - c, 1e-6)
            f = p * u + geo * (s_next[:, None] - u)
            real = cum[known[:, None] + p] - cum[known][:, None]
            err[name] += np.sum((real - f) ** 2, axis=0)
            if name == "roll":
                keep = calm(known)
                err["roll_calm"] += np.sum((real - f)[keep] ** 2, axis=0)
                bm = (cum[known] - cum[known - YEAR])[:, None] / YEAR * p
                err["bm"] += np.sum((real - bm) ** 2, axis=0)
                err["bm_calm"] += np.sum((real - bm)[keep] ** 2, axis=0)
    ratio = {k: err[k] / err["bm"] for k in ("roll", "grow")}
    ratio["calm"] = err["roll_calm"] / err["bm_calm"]
    persistence, se = roll[:, 1] + roll[:, 2], roll[:, 3]
    sd_garch = np.sqrt(roll[:, 0] / np.maximum(1 - persistence, 1e-9))
    sd_sample = np.array([np.sqrt(np.mean(y[o - WINDOW:o] ** 2)) for o in origins])
    dates = d[origins - 1]
    with (OUTPUT / "SFEigarch.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["window_end", "omega", "alpha", "beta", "se_alpha_plus_beta", "sd_garch", "sd_sample"])
        w.writerows([str(a), *(round(float(v), 6) for v in (*r, g, s))] for a, r, g, s in zip(dates, roll, sd_garch, sd_sample))
    np.savetxt(OUTPUT / "SFEigarch_mse.csv", np.column_stack([p, ratio["roll"], ratio["grow"], ratio["calm"]]), delimiter=",", header="p,ratio_window,ratio_all_past,ratio_window_without_2020", comments="", fmt=["%d"] + 3 * ["%.6f"])

    fig, axes = plt.subplots(3, 1, figsize=(5.5, 5.4), layout="constrained")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].fill_between(dates, persistence - 1.96 * se, persistence + 1.96 * se, color="#0057D9", alpha=.18, lw=0)
    axes[0].plot(dates, persistence, color="#0057D9", lw=1.2)
    axes[0].axhline(1, color="gray", lw=.8, ls="--")
    axes[0].set(ylabel=r"$\hat\alpha+\hat\beta$")
    axes[1].plot(dates, sd_garch, color="#0057D9", lw=1.2, label="GARCH(1,1), unconditional")
    axes[1].plot(dates, sd_sample, color="#E84A00", lw=1.2, label="sample")
    axes[1].set(ylabel="Std. dev. in %", xlabel="End of the estimation window", ylim=(0, None))
    axes[1].legend(frameon=False, fontsize=8, ncol=2)
    axes[2].plot(p, ratio["roll"], color="#0057D9", lw=1.2, label="moving window")
    axes[2].plot(p, ratio["grow"], color="#BA007C", lw=1.2, ls="--", label="all past returns")
    axes[2].plot(p, ratio["calm"], color="#E84A00", lw=1.2, ls="-.", label="window, without March 2020")
    axes[2].axhline(1, color="gray", lw=.8, ls="--")
    axes[2].set(xlabel="Horizon $p$ in days", ylabel=r"MSE$^{GARCH}$/MSE$^{BM}$", xlim=(1, PMAX))
    axes[2].legend(frameon=False, fontsize=8, ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0), borderaxespad=0)
    fig.savefig(OUTPUT / "SFEigarch.pdf", transparent=True, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(OUTPUT / "SFEigarch.png", dpi=180, transparent=True)
    plt.close(fig)
    cross = {k: next((int(q) for q, v in zip(p, r) if v > 1), None) for k, r in ratio.items()}
    return {"n": n, "full": full, "full_sd": float(np.sqrt(full[0] / (1 - full[1] - full[2]))), "sample_sd": float(np.sqrt(np.mean(y ** 2))),
            "range": (float(persistence.min()), str(dates[persistence.argmin()]), float(persistence.max()), str(dates[persistence.argmax()])),
            "sd_ratio": (float((sd_garch / sd_sample).min()), float((sd_garch / sd_sample).max())), "origins": len(origins),
            "forecasts": int(last - WINDOW + 1), "forecasts_calm": int(calm(np.arange(WINDOW, last + 1)).sum()), "first": str(d[WINDOW]), "cross": cross, "contains_one": float(np.mean(persistence + 1.96 * se >= 1)),
            "ratio": {k: {q: float(r[q - 1]) for q in (1, 5, 20, 60, 125, 250)} for k, r in ratio.items()},
            "alpha_range": (float(roll[:, 1].min()), float(roll[:, 1].max())), "beta_range": (float(roll[:, 2].min()), float(roll[:, 2].max())),
            "break": {"median_break": float(np.median(sim[:, 0])), "share_above_99": float(np.mean(sim[:, 0] > .99))}}


if __name__ == "__main__":
    for k, v in main().items():
        print(k, v)
