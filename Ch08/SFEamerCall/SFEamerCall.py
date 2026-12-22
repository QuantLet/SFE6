"""European and American calls with and without a continuous dividend yield (Figure 8.3).

Textbook call of Table 7.1 (K = 210, tau = 0.5, sigma = 0.25, r = 0.04545). Left panel: no dividend,
b = r, the American call equals the European call (Theorem 8.1). Right panel: an assumed dividend yield
d = 5%, b = r - d < r: the American call (trinomial tree a.) of Section 8.2, n = 500 steps) is worth more
than the European call (Black-Scholes) and meets the intrinsic value S - K at the critical price S*.
Both panels show the lower bound S exp((b - r) tau) - K exp(-r tau) of the European call.

Author: Daniel Traian Pele
"""
import csv
from math import erf, exp, log, sqrt
from pathlib import Path

import numpy as np

OUTPUT = Path(__file__).resolve().parent
S0, K, TAU, SIGMA, R, D = 230., 210., .5, .25, .04545, .05

def trinomial(S, K, tau, sigma, r, b=None, n=500, put=False, american=False):
    """Trinomial model a.) of Section 8.2: u1 = u^2, u2 = 1, u3 = 1/u^2, p1 = p^2, p2 = 2p(1-p), p3 = (1-p)^2,
    with the binomial parameters u = exp(sigma sqrt(dt/2)) and p = 1/2 + (b - sigma^2/2) sqrt(dt/2) / (2 sigma).
    For American options the value at each node is the maximum of the discounted expectation and the
    intrinsic value."""
    b = r if b is None else b
    dt_ = tau / n
    u = exp(sigma * sqrt(dt_ / 2))
    p = .5 + .5 * (b - sigma ** 2 / 2) * sqrt(dt_ / 2) / sigma
    p1, p2, p3 = p * p, 2 * p * (1 - p), (1 - p) ** 2
    disc = exp(-r * dt_)

    def payoff(s):
        return np.maximum(K - s, 0.) if put else np.maximum(s - K, 0.)

    V = payoff(S * u ** (2 * np.arange(-n, n + 1)))
    for j in range(n - 1, -1, -1):
        V = disc * (p1 * V[2:] + p2 * V[1:-1] + p3 * V[:-2])
        if american:
            V = np.maximum(V, payoff(S * u ** (2 * np.arange(-j, j + 1))))
    return float(V[0])


def critical_price(K, tau, sigma, r, b=None, put=False, n=500, tol=1e-6):
    """Critical price S** (put) or S* (call) for the time to maturity tau: the boundary between the share
    prices where the American option equals its intrinsic value and those where it is worth more (bisection)."""
    lo, hi = (1e-6 * K, K) if put else (K, 20 * K)
    while hi - lo > tol * K:
        mid = (lo + hi) / 2
        intrinsic = K - mid if put else mid - K
        exercised = trinomial(mid, K, tau, sigma, r, b, n, put, True) - intrinsic < 1e-9 * K
        if exercised == put:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def Phi(x):
    return .5 * (1 + erf(x / sqrt(2)))


def black_scholes(S, K, tau, sigma, r, b=None, put=False):
    b = r if b is None else b
    y = (log(S / K) + (b - sigma ** 2 / 2) * tau) / (sigma * sqrt(tau))
    call = S * exp((b - r) * tau) * Phi(y + sigma * sqrt(tau)) - K * exp(-r * tau) * Phi(y)
    return call - S * exp((b - r) * tau) + K * exp(-r * tau) if put else call


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})

    grid = np.linspace(120, 340, 89)
    rows, out = [], {}
    for d in (0., D):
        b = R - d
        eur = np.array([black_scholes(s, K, TAU, SIGMA, R, b) for s in grid])
        am = np.array([trinomial(s, K, TAU, SIGMA, R, b, n=500, american=True) for s in grid])
        rows.append((d, eur, am))
        out[f"am_{d:.2f}"] = trinomial(S0, K, TAU, SIGMA, R, b, n=500, american=True)
        out[f"eur_{d:.2f}"] = black_scholes(S0, K, TAU, SIGMA, R, b)
        out[f"eurtree_{d:.2f}"] = trinomial(S0, K, TAU, SIGMA, R, b, n=500)
    s_star = critical_price(K, TAU, SIGMA, R, b=R - D)
    out["s_star"] = s_star
    with (OUTPUT / "SFEamerCall.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["share_price", "european_call_d0", "american_call_d0", "european_call_d5", "american_call_d5"])
        for i, s in enumerate(grid):
            writer.writerow([round(s, 2)] + [round(v[i], 4) for _, e, a in rows for v in (e, a)])

    fig, axes = plt.subplots(1, 2, figsize=(5.5, 3.3), layout="constrained", sharey=True)
    titles = (r"$d=0$, $b=r$: $C_{am}=C_{eur}$", rf"$d={100 * D:.0f}\%$, $b<r$: $C_{{am}}>C_{{eur}}$")
    for ax, (d, eur, am), title in zip(axes, rows, titles):
        b = R - d
        ax.spines[["top", "right"]].set_visible(False)
        ax.plot(grid, am, color="#0057D9", lw=1.4, label=r"American call $C_{am}$")
        ax.plot(grid, eur, color="#E84A00", lw=1.1, ls="--", label=r"European call $C_{eur}$")
        ax.plot(grid, np.maximum(grid - K, 0), color="black", lw=.8, label=r"Intrinsic value $\max(S-K,0)$")
        ax.plot(grid, np.maximum(grid * exp((b - R) * TAU) - K * exp(-R * TAU), 0), color="0.5", lw=.8, ls=":",
                label=r"$\max(Se^{(b-r)\tau}-Ke^{-r\tau},0)$")
        ax.set_title(title, fontsize=8.5)
        ax.set_xlabel("Share price $S$")
        ax.set_xlim(grid[0], grid[-1])
        ax.set_ylim(0, None)
    axes[1].axvline(s_star, color="0.55", lw=.8, ls="-.")
    axes[1].text(s_star, axes[1].get_ylim()[1] * .97, f" $S^*={s_star:.1f}$", fontsize=8, va="top", color="0.3",
                 ha="right")
    axes[0].set_ylabel("Call value")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=2, frameon=False, fontsize=7.5)
    fig.savefig(OUTPUT / "SFEamerCall.pdf", transparent=True, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(OUTPUT / "SFEamerCall.png", dpi=180, transparent=True)
    plt.close(fig)
    return out


if __name__ == "__main__":
    for key, value in main().items():
        print(f"{key:>12}: {value:.4f}")
