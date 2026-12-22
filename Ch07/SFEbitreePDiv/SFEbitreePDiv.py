"""Binomial tree for a European call when the dividend is a percentage of the stock price (Table 7.4).

S0 = 230, K = 210, tau = 0.5, sigma = 0.25, r = 0.04545, five steps; a dividend of delta = 1% of the
stock price is paid at t* = 0.15, so every price from t_2 = 0.2 on is multiplied by (1 - delta).

Author: Daniel Traian Pele
"""
import csv
from math import exp, sqrt
from pathlib import Path

OUTPUT = Path(__file__).resolve().parent


def tree(S0=230., K=210., tau=.5, sigma=.25, r=.04545, n=5, delta=.01, t_star=.15, call=True):
    dt_ = tau / n
    u = exp(sigma * sqrt(dt_))
    p = .5 + .5 * (r - sigma ** 2 / 2) * sqrt(dt_) / sigma
    i = next(j for j in range(n + 1) if j * dt_ >= t_star - 1e-12)       # t_{i-1} < t* <= t_i
    factor = [1. if j < i else 1 - delta for j in range(n + 1)]
    plain = [[S0 * u ** (2 * k - j) for k in range(j + 1)] for j in range(n + 1)]
    actual = [[factor[j] * s for s in plain[j]] for j in range(n + 1)]
    sign = 1 if call else -1
    option = [None] * (n + 1)
    option[n] = [max(sign * (s - K), 0.) for s in actual[n]]
    for j in range(n - 1, -1, -1):
        option[j] = [exp(-r * dt_) * (p * option[j + 1][k + 1] + (1 - p) * option[j + 1][k]) for k in range(j + 1)]
    return {"u": u, "p": p, "i": i, "factor": factor, "plain": plain, "actual": actual, "option": option, "n": n,
            "dt": dt_}


def layout(t, levels):
    """Rows of the printed table: option value V_j^k in the row of its level, the price in parentheses below."""
    n = t["n"]
    rows = [[f"{lv:.5f}"] + [""] * (n + 1) for lv in levels] + [[""] + [""] * (n + 1)]
    for j in range(n + 1):
        for k in range(j + 1):
            m = 2 * k - j
            r = n - m
            rows[r][j + 1] = f"{t['option'][j][k]:.3f}"
            rows[r + 1][j + 1] = f"({t['actual'][j][k]:.2f})"
    return rows


def main():
    t = tree()
    n = t["n"]
    levels = [230. * t["u"] ** m for m in range(n, -n - 1, -1)]
    rows = layout(t, levels)
    with (OUTPUT / "SFEbitreePDiv.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["stock_price"] + [f"t={j * t['dt']:.1f}" for j in range(n + 1)])
        writer.writerows(rows)
        writer.writerow(["dividend_factor"] + [f"{x:.2f}" for x in t["factor"]])
    return {"V0": t["option"][0][0], "V54": t["option"][5][4], "i": t["i"], "rows": rows, "factor": t["factor"]}


if __name__ == "__main__":
    out = main()
    print("V0", out["V0"], "V_5^4", out["V54"], "i", out["i"])
