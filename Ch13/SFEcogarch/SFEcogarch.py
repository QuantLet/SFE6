"""Simulation and pseudo maximum likelihood estimation of a COGARCH(1,1) process (Section 13.5.3, Figure 13.14, Table 13.8).

Driving process: compound Poisson process with standard normal jumps and rate 1 per day, so that E[L(1)] = 0 and E[L(1)^2] = 1.
Parameters beta = 0.08, eta = 0.10, varphi = 0.06; stationary variance beta / (eta - varphi) = 2. Between jumps the variance
solves d sigma^2 = (beta - eta sigma^2) dt exactly, a jump z multiplies it by 1 + varphi z^2. The returns are observed at
irregular times with exponential gaps. PML of Maller, Mueller and Szimayer (2008), R = 200 replications over about 2500 days:
gaps of mean one day (n = 2500), the same data with all gaps set to one, and gaps of mean 0.2 days (n = 12500).

Author: Daniel Traian Pele
"""
import csv
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
from scipy.optimize import minimize

OUTPUT = Path(__file__).resolve().parent
BETA, ETA, PHI, N, R, FINE, SEED = .08, .10, .06, 2500, 200, 5, 2026


def simulate(rng, n, gap=1.):
    """Observation times, returns Y_i, and jump times with sigma^2 just after each jump."""
    t_obs = np.cumsum(rng.exponential(gap, n))
    m = rng.poisson(t_obs[-1])
    t_jump, z = np.sort(rng.uniform(0, t_obs[-1], m)), rng.standard_normal(m)
    level, s2, last = BETA / ETA, BETA / (ETA - PHI), 0.
    dg, after = np.empty(m), np.empty(m)
    for k in range(m):
        s2 = level + (s2 - level) * np.exp(-ETA * (t_jump[k] - last))  # sigma^2 just before the jump
        dg[k] = np.sqrt(s2) * z[k]
        s2 *= 1 + PHI * z[k] ** 2
        after[k], last = s2, t_jump[k]
    cell = np.searchsorted(t_obs, t_jump)
    return t_obs, np.bincount(cell, dg, minlength=n)[:n], t_jump, after


def conditional_variance(par, y, dt):
    """rho_i^2 of Section 13.5.3 with the GARCH-type recursion for sigma_i^2."""
    b, eta, phi = par
    d, decay = eta - phi, np.exp(-eta * dt)
    mean = b / d
    w, rest = (-np.expm1(-d * dt) / d).tolist(), (mean * dt).tolist()
    s2, rho = mean, []
    for wi, ri, ci, gi in zip(w, rest, (b * dt + phi * decay * y ** 2).tolist(), decay.tolist()):
        rho.append((s2 - mean) * wi + ri)
        s2 = ci + gi * s2
    return np.array(rho)


def estimate(y, dt):
    def f(q):  # eta > varphi > 0, beta > 0
        phi = np.exp(q[1])
        rho = conditional_variance((np.exp(q[0]), phi + np.exp(q[2]), phi), y, dt)
        return .5 * np.mean(np.log(rho) + y ** 2 / rho)
    d0, phi0 = .04, .05
    r = minimize(f, np.log([y.var() / dt.mean() * d0, phi0, d0]), method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-8, "maxiter": 800})
    phi = np.exp(r.x[1])
    return np.exp(r.x[0]), phi + np.exp(r.x[2]), phi


def replicate(i):
    t, y, *_ = simulate(np.random.default_rng([SEED, i]), N)
    tf, yf, *_ = simulate(np.random.default_rng([SEED, i, 1]), FINE * N, 1 / FINE)
    return estimate(y, np.diff(np.r_[0., t])), estimate(y, np.ones(N)), estimate(yf, np.diff(np.r_[0., tf]))


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    with ProcessPoolExecutor(max_workers=4) as pool:
        est = np.array(list(pool.map(replicate, range(R), chunksize=5)))  # R x (actual gaps, unit gaps, fine sampling) x (beta, eta, varphi)
    true = np.array([BETA, ETA, PHI])
    out = {k: {"median": np.median(est[:, j], axis=0), "q1": np.quantile(est[:, j], .25, axis=0), "q3": np.quantile(est[:, j], .75, axis=0)}
           for j, k in enumerate(("actual", "unit", "fine"))}
    with (OUTPUT / "SFEcogarch.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sampling", "parameter", "true", "median", "lower_quartile", "upper_quartile"])
        for k, r in out.items():
            for j, p in enumerate(("beta", "eta", "varphi")):
                w.writerow([k, p, true[j], *(round(float(r[s][j]), 6) for s in ("median", "q1", "q3"))])

    # one path, first 250 days, with the variance filtered from the irregular observations at the true parameters
    t, y, tj, after = simulate(np.random.default_rng([SEED, 0]), N)
    dt = np.diff(np.r_[0., t])
    rho = conditional_variance(true, y, dt) / dt
    end = 250
    grid = np.linspace(0, end, 5001)
    k = np.searchsorted(tj, grid, side="right") - 1
    s0, t0 = np.where(k >= 0, after[k], BETA / (ETA - PHI)), np.where(k >= 0, tj[k], 0)
    s2 = BETA / ETA + (s0 - BETA / ETA) * np.exp(-ETA * (grid - t0))
    fig, axes = plt.subplots(2, 1, figsize=(5.5, 3.5), sharex=True, layout="constrained")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    show = t <= end
    axes[0].vlines(t[show], 0, y[show], color="#0057D9", lw=.8)
    axes[0].axhline(0, color="black", lw=.4)
    axes[0].set_ylabel("$Y_i$")
    axes[1].plot(grid, np.sqrt(s2), color="#0057D9", lw=.9, label=r"$\sigma(t)$")
    axes[1].plot(t[show], np.sqrt(rho[show]), ".", color="#E84A00", ms=3, label=r"$\hat\rho_i/\sqrt{\Delta t_i}$")
    axes[1].set(xlabel="Time in days", ylabel="Volatility", xlim=(0, end))
    axes[1].legend(frameon=False, ncol=2, fontsize=8)
    fig.savefig(OUTPUT / "SFEcogarch.pdf", transparent=True, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(OUTPUT / "SFEcogarch.png", dpi=180, transparent=True)
    plt.close(fig)

    # check of the conditional variance: mean of Y^2 given sigma^2(0) = s and a gap of length D, by simulation
    rng, D, s, M = np.random.default_rng([SEED, 10 ** 6]), 5., 6., 200000
    var, last = np.full(M, s), np.zeros(M)
    clock, g = rng.exponential(1., M), np.zeros(M)
    while (alive := clock < D).any():
        i = np.flatnonzero(alive)
        z = rng.standard_normal(len(i))
        v = BETA / ETA + (var[i] - BETA / ETA) * np.exp(-ETA * (clock[i] - last[i]))
        g[i] += np.sqrt(v) * z
        var[i], last[i] = v * (1 + PHI * z ** 2), clock[i]
        clock[i] += rng.exponential(1., len(i))
    d, mean = ETA - PHI, BETA / (ETA - PHI)
    out["check"] = {"simulated": float(np.mean(g ** 2)), "se": float(np.std(g ** 2) / M ** .5),
                    "formula": (s - mean) * (1 - np.exp(-d * D)) / d + mean * D, "fifth": (s - mean) * (np.exp(d * D) - 1) / d + mean * D}
    return out


if __name__ == "__main__":
    print(main())
