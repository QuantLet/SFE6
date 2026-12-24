"""GARCH and TGARCH option prices against Black-Scholes prices in a simulation (Section 15.5, Table 15.2, Figure 15.5).

Zero interest rate, risk neutral measure of Duan with lambda = 0.05, beta = 0.85, (alpha_1 + alpha_2)/2 = 0.10, unconditional standard
deviation 1.2 percent per day under P in all three groups: symmetric (0.10, 0.10), leverage (0.17, 0.03), inverse leverage (0.03,
0.17). The variance starts at its unconditional value. 400 000 paths, antithetic, prices scaled to the martingale property. The left
panel of the figure shows the bound of inequality (15.25) divided by alpha_2 as a function of lambda.

Author: Daniel Traian Pele
"""
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr

OUTPUT = Path(__file__).resolve().parent

GROUPS = {"symmetric": (.10, .10), "leverage": (.17, .03), "inverse": (.03, .17)}
BETA, LAMBDA, SD, PATHS, SEED = .85, .05, .012, 400_000, 2026
MATURITY, MONEYNESS = (30, 90), (.9, .95, 1., 1.05, 1.1)
GRID = np.linspace(.88, 1.12, 13)


def psi(u):
    return u * np.exp(-u * u / 2) / np.sqrt(2 * np.pi) + (1 + u * u) * ndtr(u)


def bs(m, s):
    d = -np.log(m) / s + s / 2
    return ndtr(d) - m * ndtr(d - s)


def simulate(name):
    a1, a2 = GROUPS[name]
    w = SD ** 2 * (1 - (a1 + a2) / 2 - BETA)
    rng = np.random.default_rng(SEED)
    v, s, res = np.full(PATHS, SD ** 2), np.ones(PATHS), {}
    for t in range(1, MATURITY[-1] + 1):
        z = rng.standard_normal(PATHS // 2)
        z = np.concatenate([z, -z])
        s *= 1 + np.sqrt(v) * z
        new = w + np.where(z < LAMBDA, a1, a2) * v * (z - LAMBDA) ** 2 + BETA * v
        if t == MATURITY[-1]:
            res["cov"] = float((z * new).mean() / v.mean())
            res["sd90"] = float(np.sqrt(new.mean()))
        v = new
        if t in MATURITY:
            x = s / s.mean()
            for m in sorted({*MONEYNESS, *GRID.round(4)}):
                c = np.maximum(x - m, 0)
                pair = (c[:PATHS // 2] + c[PATHS // 2:]) / 2
                res[t, float(m)] = (float(c.mean()), float(pair.std() / np.sqrt(PATHS // 2)))
    q = psi(LAMBDA) * (a1 - a2) + a2 * (1 + LAMBDA ** 2) + BETA
    res["sdQ"] = float(np.sqrt(w / (1 - q)))
    res["sd90_theory"] = float(np.sqrt(w / (1 - q) + q ** 90 * (SD ** 2 - w / (1 - q))))
    res["cov_theory"] = float(-2 * (LAMBDA * a2 + (np.exp(-LAMBDA ** 2 / 2) / np.sqrt(2 * np.pi) + LAMBDA * ndtr(LAMBDA)) * (a1 - a2)))
    return name, res


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    with ProcessPoolExecutor(3) as pool:
        out = dict(pool.map(simulate, GROUPS))
    rows = []
    for t in MATURITY:
        for m in MONEYNESS:
            b = float(bs(m, SD * np.sqrt(t)))
            out["BS", t, m] = b
            rows.append([t, m, round(100 * b, 4), *(round(100 * (out[g][t, m][0] / b - 1), 3) for g in GROUPS), *(round(100 * out[g][t, m][1] / b, 3) for g in GROUPS)])
    with (OUTPUT / "SFEgarchOptions.csv").open("w", newline="") as f:
        c = csv.writer(f)
        c.writerow(["days", "K/F", "BS_percent", *(f"{g}_deviation_percent" for g in GROUPS), *(f"{g}_se" for g in GROUPS)])
        c.writerows(rows)
    fig, ax = plt.subplots(1, 2, figsize=(5.5, 2.7), layout="constrained")
    lam = np.linspace(.001, 1, 400)
    ax[0].plot(lam, (2 * psi(lam) - 1 - 2 * lam ** 2) / (2 * psi(lam) - 1), color="black", lw=1.3)
    ax[0].axhline(0, color="black", lw=.5)
    ax[0].set(xlabel=r"$\lambda$", ylabel=r"Bound for $\alpha_1/\alpha_2$")
    for (g, c, l) in (("symmetric", "#0057D9", "symmetric"), ("leverage", "#E84A00", "leverage"), ("inverse", "#BA007C", "inverse leverage")):
        iv = [brentq(lambda s: bs(m, s * np.sqrt(30)) - out[g][30, float(m)][0], .001, .1) for m in GRID.round(4)]
        ax[1].plot(GRID, 100 * np.sqrt(250) * np.array(iv), color=c, lw=1.3, label=l)
    ax[1].axhline(100 * np.sqrt(250) * SD, color="black", lw=.7, ls=":")
    ax[1].set(xlabel="$K/F$", ylabel="Implied volatility in %")
    ax[1].legend(frameon=False, fontsize=7)
    for a in np.ravel(ax):
        a.spines[["top", "right"]].set_visible(False)
    for e in ("pdf", "png"):
        fig.savefig(OUTPUT / f"SFEgarchOptions.{e}", dpi=200, transparent=True, metadata={"CreationDate": None, "ModDate": None} if e == "pdf" else {"Software": None})
    plt.close(fig)
    for x in (.05, .1, .5):
        out["bound", x] = float((2 * psi(x) - 1 - 2 * x * x) / (2 * psi(x) - 1))
    out["zero"] = float(brentq(lambda x: 2 * psi(x) - 1 - 2 * x * x, .1, 3)) if (2 * psi(.1) - 1 - .02) * (2 * psi(3.) - 1 - 18) < 0 else float("nan")
    return out


if __name__ == "__main__":
    for k, v in main().items():
        print(k, v)
