"""Daily profit and loss of straddle portfolios: full valuation and Taylor approximations (Section 20.4, Table 20.5, Figure 20.5).

Every day the portfolio is set up with straddles on the S&P 500 at the forward (K = S exp(r tau)) for 30 and 184 days, valued with the VIX and VIX6M;
the next day it is valued with the new index, volatilities and one trading day less. The volatility of the given strike is assumed to change like the index of
its maturity. Units: percent of the index.
Portfolios: "equal"  +1 short straddle, -1 long straddle;  "gamma"  +1 short straddle and as many long ones sold as make gamma zero.

Author: Daniel Traian Pele
"""
import sys
from pathlib import Path

import numpy as np

OUTPUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUTPUT.parent / "SFEVolaPCA"))
from scipy.stats import norm  # noqa: E402

from SFEVolaPCA import BLUE, GREY, RED, pyplot, save, vix, write  # noqa: E402

TAU = np.array([30, 184]) / 365


def straddle(S, K, r, tau, s):
    """Value and derivatives of a straddle: delta, gamma, theta (per year), vega, rho, vanna, volga."""
    q = s * np.sqrt(tau)
    y = (np.log(S / K) + (r - s ** 2 / 2) * tau) / q                       # notation of the Black-Scholes formula in Chapter 6
    d, f, e = y + q, norm.pdf(y + q), np.exp(-r * tau)
    call = S * norm.cdf(d) - K * e * norm.cdf(y)
    return {"value": 2 * call - S + K * e, "delta": 2 * norm.cdf(d) - 1, "gamma": 2 * f / (S * q), "theta": -S * f * s / np.sqrt(tau) - r * K * e * (2 * norm.cdf(y) - 1),
            "vega": 2 * S * f * np.sqrt(tau), "rho": tau * K * e * (2 * norm.cdf(y) - 1), "vanna": -2 * f * y / s, "volga": 2 * S * f * np.sqrt(tau) * d * y / s}


def main():
    plt = pyplot()
    day, x, S, r = vix()
    v = x[:, [1, 3]] / 100
    dt = np.diff(day).astype(int)[:, None] / 365
    s0, s1, S0, S1, r0, r1 = v[:-1], v[1:], S[:-1, None], S[1:, None], r[:-1, None], r[1:, None]
    K = S0 * np.exp(r0 * TAU)
    a, b = straddle(S0, K, r0, TAU, s0), straddle(S1, K, r1, TAU - dt, s1)
    dS, dv = S1 - S0, s1 - s0
    exact = b["value"] - a["value"]
    steps = {"vega": a["vega"] * dv, "delta, gamma, theta, rho": a["delta"] * dS + a["gamma"] * dS ** 2 / 2 + a["theta"] * dt + a["rho"] * (r1 - r0), "vanna, volga": a["vanna"] * dS * dv + a["volga"] * dv ** 2 / 2}
    ratio = a["gamma"][:, 0] / a["gamma"][:, 1]
    W = {"equal": np.c_[np.ones(len(ratio)), -np.ones(len(ratio))], "gamma": np.c_[np.ones(len(ratio)), -ratio]}
    out, rows = {"n": len(exact), "ratio": float(np.median(ratio)), "ratio_range": np.quantile(ratio, [.05, .95]).tolist()}, []
    port = {}
    for name, w in W.items():
        pl = 100 * (exact * w).sum(axis=1) / S[:-1]
        port[name] = pl
        app, o = np.zeros(len(pl)), {"sd": float(pl.std()), "mean": float(pl.mean()), "worst": float(pl.min()), "best": float(pl.max())}
        for k, t in steps.items():
            app = app + 100 * (t * w).sum(axis=1) / S[:-1]
            o[k] = float(100 * (1 - ((pl - app) ** 2).sum() / (pl ** 2).sum()))
            rows.append((name, k, o[k]))
        g = 100 * a["gamma"] * w * (.01 * S0) ** 2 / 2 / S0
        o["gamma_1pct"], o["vega_point"] = float(np.median(g.sum(axis=1))), float(np.median((a["vega"] * w).sum(axis=1) / S[:-1]))
        o["up"] = float(100 * (pl[dv[:, 0] > 0] > 0).mean())                # days with a rising VIX on which the portfolio gains
        out[name] = o
    c = np.polyfit(dv[:, 1], dv[:, 0], 1)
    out["beta"], out["need"] = float(c[0]), float(TAU[1] / TAU[0])
    up = dv[:, 0] > .02                                                  # VIX up by more than two points
    rat = dv[up, 0] / np.where(dv[up, 1] > 0, dv[up, 1], np.nan)
    out["big"] = {"n": int(up.sum()), "median_ratio": float(np.nanmedian(rat)), "share_above_need": float(100 * np.mean((rat > TAU[1] / TAU[0]) | np.isnan(rat)))}
    write(OUTPUT / "SFEstraddleRisk.csv", ["portfolio", "terms_up_to", "r2_pct"], rows)
    fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.7), layout="constrained")
    for q, name, title in zip(ax, W, ("one straddle against one", "gamma-neutral ratio")):
        q.plot(100 * dv[:, 0], port[name], ".", ms=2.5, color=BLUE if name == "equal" else RED)
        q.axhline(0, color=GREY, lw=.6)
        q.axvline(0, color=GREY, lw=.6)
        q.set(title=title, xlabel="change of the VIX in points")
    ax[0].set(ylabel="profit in % of the index")
    save(fig, OUTPUT / "SFEstraddleRisk")
    return out


if __name__ == "__main__":
    for k, v in main().items():
        print(k, v)
