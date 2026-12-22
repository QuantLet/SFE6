"""Early exercise boundary S*(t) of an American call on an asset with a continuous dividend yield (Figure 8.2).

The parameters are those of the textbook call of Table 7.1 (S0 = 230, K = 210, tau = 0.5, sigma = 0.25,
r = 0.04545) with an assumed continuous dividend yield d = 5%, so that b = r - d < r and early exercise
can be optimal (Theorem 8.1). The boundary is computed with the trinomial tree a.) of Section 8.2 with
n = 500 steps; for each remaining time to maturity the critical price is found by bisection. Close to maturity S*(t) tends to max(K, rK/d).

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

    # S*(t) for t in [0, T): the critical price of a call with the remaining time to maturity T - t.
    # The grid is denser close to maturity, where the boundary falls steeply to its limit max(K, rK/d).
    remaining = TAU * np.linspace(1, .01, 60) ** 2
    t = TAU - remaining
    s = np.array([critical_price(K, x, SIGMA, R, b=R - D) for x in remaining])
    c_am = trinomial(S0, K, TAU, SIGMA, R, b=R - D, n=500, american=True)
    c_eur = black_scholes(S0, K, TAU, SIGMA, R, b=R - D)
    limit = max(K, R * K / D)
    with (OUTPUT / "SFEexerBoundary.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["time_t", "critical_price_S_star"])
        writer.writerows([[round(a, 5), round(b, 4)] for a, b in zip(t[::10], s[::10])])

    fig, ax = plt.subplots(figsize=(5.5, 3.6), layout="constrained")
    ax.spines[["top", "right"]].set_visible(False)
    top = 1.08 * s.max()
    t_fill, s_fill = np.append(t, TAU), np.append(s, max(K, R * K / D))
    ax.fill_between(t_fill, s_fill, top, color="#0057D9", alpha=.10, lw=0)
    t, s = np.append(t, TAU), np.append(s, max(K, R * K / D))
    ax.plot(t, s, color="#0057D9", lw=1.5, label=r"Exercise boundary $S^*(t)$")
    ax.axhline(K, color="black", lw=.8, ls="-.", label=f"Strike $K={K:.0f}$")
    ax.axvline(TAU, color="0.4", lw=.8)
    ax.text(.03, top * .985, "Call is exercised: $C_{am}=S-K$", fontsize=8, va="top", color="#0057D9")
    ax.text(.03, (K + s.min()) / 2 * .93,
            "Call is held: Black–Scholes equation,\n$C$ and $\\partial C/\\partial S$ continuous",
            fontsize=8, va="top", color="0.2")
    ax.text(TAU, K * .9, "  $C=\\max(S_T-K,0)$", fontsize=8, ha="right", va="top", color="0.2")
    ax.set_xlim(0, TAU * 1.01)
    ax.set_ylim(K * .8, top)
    ax.set_xlabel("Time $t$ (years)")
    ax.set_ylabel("Share price $S$")
    fig.legend(loc="outside lower center", ncols=2, frameon=False, fontsize=7.5)
    fig.savefig(OUTPUT / "SFEexerBoundary.pdf", transparent=True, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(OUTPUT / "SFEexerBoundary.png", dpi=180, transparent=True)
    plt.close(fig)
    return {"s_star_0": float(s[0]), "s_star_end": float(s[-2]), "t_end": float(t[-2]), "limit": limit, "d": D,
            "c_am": c_am, "c_eur": c_eur}


if __name__ == "__main__":
    for key, value in main().items():
        print(f"{key:>10}: {value:.4f}")
