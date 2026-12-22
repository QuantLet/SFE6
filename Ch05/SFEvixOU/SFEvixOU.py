"""Ornstein-Uhlenbeck and Cox-Ingersoll-Ross dynamics fitted to the daily VIX.

OU: the exact discretisation is an AR(1), X_i = c + phi X_{i-1} + e_i with phi = exp(-alpha dt),
mu = c / (1 - phi) and Var(e) = sigma^2 (1 - phi^2) / (2 alpha).
CIR: the Euler scheme gives (X_i - X_{i-1}) / sqrt(X_{i-1}) = alpha mu dt / sqrt(X_{i-1}) - alpha dt sqrt(X_{i-1})
+ sigma sqrt(dt) Z_i, estimated by least squares. dt = 1/252, VIX in index points.
Author: Daniel Traian Pele
"""
import csv
from datetime import date
from pathlib import Path

import numpy as np

OUTPUT = Path(__file__).resolve().parent
DT, SEED = 1 / 252, 2026


def load():
    rows = []
    with (OUTPUT / "observations.csv").open() as f:
        for row in csv.DictReader(f):
            rows.append((date.fromisoformat(row["date"]), float(row["value"])))
    return rows


def fit_ou(x):
    X = np.column_stack([np.ones(len(x) - 1), x[:-1]])
    (c, phi), *_ = np.linalg.lstsq(X, x[1:], rcond=None)
    e = x[1:] - X @ np.array([c, phi])
    alpha = -np.log(phi) / DT
    mu = c / (1 - phi)
    sigma = e.std(ddof=2) * np.sqrt(2 * alpha / (1 - phi ** 2))
    return {"alpha": alpha, "mu": mu, "sigma": sigma, "phi": phi, "half_life_days": np.log(2) / alpha / DT}


def fit_cir(x):
    root = np.sqrt(x[:-1])
    y = np.diff(x) / root
    X = np.column_stack([1 / root, root])
    (b1, b2), *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ np.array([b1, b2])
    alpha = -b2 / DT
    mu = b1 / (alpha * DT)
    sigma = e.std(ddof=2) / np.sqrt(DT)
    return {"alpha": alpha, "mu": mu, "sigma": sigma, "half_life_days": np.log(2) / alpha / DT,
            "feller": 2 * alpha * mu, "sigma2": sigma ** 2}


def simulate_cir(alpha, mu, sigma, x0, n, rng):
    x = np.empty(n)
    x[0] = x0
    for i in range(1, n):
        x[i] = x[i - 1] + alpha * (mu - x[i - 1]) * DT + sigma * np.sqrt(max(x[i - 1], 0) * DT) * rng.standard_normal()
    return x


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    rows = load()
    d, x = zip(*rows)
    x = np.array(x)
    ou, cir = fit_ou(x), fit_cir(x)
    dx, lag = np.diff(x), x[:-1]
    low, high = lag < 15, lag > 30                         # does the size of daily changes grow with the level?
    sd_low, sd_high = dx[low].std(), dx[high].std()
    level_low, level_high = lag[low].mean(), lag[high].mean()
    sim = simulate_cir(cir["alpha"], cir["mu"], cir["sigma"], x[0], len(x), np.random.default_rng(SEED))
    with (OUTPUT / "SFEvixOU_summary.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["model", "alpha", "mu", "sigma", "half_life_days", "phi", "feller_2_alpha_mu", "sigma_squared"])
        writer.writerow(["OU", round(ou["alpha"], 3), round(ou["mu"], 3), round(ou["sigma"], 3),
                         round(ou["half_life_days"], 2), round(ou["phi"], 5), "", ""])
        writer.writerow(["CIR", round(cir["alpha"], 3), round(cir["mu"], 3), round(cir["sigma"], 3),
                         round(cir["half_life_days"], 2), "", round(cir["feller"], 2), round(cir["sigma2"], 2)])
        writer.writerow([])
        writer.writerow(["start", "end", "n", "mean_vix", "max_vix", "max_date", "sd_change_below_15",
                         "mean_level_below_15", "sd_change_above_30", "mean_level_above_30", "days_below_15", "days_above_30"])
        imax = int(np.argmax(x))
        writer.writerow([d[0], d[-1], len(x), round(x.mean(), 2), round(x.max(), 2), d[imax], round(sd_low, 3),
                         round(level_low, 2), round(sd_high, 3), round(level_high, 2), int(low.sum()), int(high.sum())])
    with (OUTPUT / "SFEvixOU.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["date", "vix", "simulated_cir"])
        writer.writerows([[di, xi, round(si, 3)] for di, xi, si in zip(d, x, sim)])
    fig, ax = plt.subplots(figsize=(5.5, 2.95), layout="constrained")
    ax.spines[["top", "right"]].set_visible(False)
    ax.plot(d, x, color="#BA007C", lw=.7, label=f"VIX, {d[0]:%d %B %Y} to {d[-1]:%d %B %Y}")
    ax.plot(d, sim, color="#0057D9", lw=.6, alpha=.8, label="Simulated CIR path with the fitted parameters")
    ax.axhline(cir["mu"], color="black", lw=1.1, label=rf"Fitted long-run mean $\hat\mu={cir['mu']:.1f}$")
    ax.set(ylabel="Index points", ylim=(0, None))
    fig.legend(loc="outside lower center", ncols=2, frameon=False, fontsize=8)
    fig.savefig(OUTPUT / "SFEvixOU.pdf", transparent=True, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(OUTPUT / "SFEvixOU.png", dpi=180, transparent=True)
    plt.close(fig)
    late = np.array([di.year >= 2021 for di in d])        # largest close after the 2020 crash
    ilate = int(np.flatnonzero(late)[np.argmax(x[late])])
    return {"ou": ou, "cir": cir, "sd_low": sd_low, "sd_high": sd_high, "level_low": level_low,
            "level_high": level_high, "start": d[0], "end": d[-1], "n": len(x), "mean": x.mean(),
            "max": x.max(), "max_date": d[int(np.argmax(x))], "days_low": int(low.sum()), "days_high": int(high.sum()),
            "max_late": x[ilate], "max_late_date": d[ilate]}


if __name__ == "__main__":
    print(main())
