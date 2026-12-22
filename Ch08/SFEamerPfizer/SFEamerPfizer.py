"""American and European options on Pfizer with the dividend of 6 November 2026 (Table 8.5).

Pfizer went ex-dividend on 6 November 2026 with a cash dividend of 0.43 USD. Call and put have the strike
K = 28 USD and run from 27 August to 25 November 2026, as in Chapter 7 (SFEdivPfizer): the volatility is
computed from the 60 dividend-adjusted daily returns before 27 August 2026, the rate is the one-year Treasury
zero yield SVENY01. Two trinomial trees a.) (Section 8.2, 500 steps) describe the dividend:
(i) as a fixed amount of money, a tree for the random component S~_t = S_t - D_t to which the present value
D_t of the dividend is added before the ex-dividend date; (ii) as a percentage delta of the share price,
the dividend relative to the forward price at t*. For European options both trees agree (Chapter 7);
for American options they do not. The script also checks the bounds of Theorem 8.2 and computes the
cum-dividend critical price on 5 November 2026, the last day on which exercising the call captured the
dividend: early exercise pays if S - K exceeds the value of the call on the ex-dividend share, which after
the dividend is the Black-Scholes value (Theorem 8.1).

Author: Daniel Traian Pele
"""
import csv
import datetime as dt
import statistics
from math import ceil, erf, exp, log, sqrt
from pathlib import Path

import numpy as np

OUTPUT = Path(__file__).resolve().parent
START, END, EX_DATE, LAST_CUM = "2026-08-27", "2026-11-25", "2026-11-06", "2026-11-05"
STEPS = 500


def history(series):
    with (OUTPUT / "observations.csv").open() as data:
        return {row["date"]: float(row["value"]) for row in csv.DictReader(data) if row["series"] == series}


def dividend():
    with (OUTPUT / "PFE_dividends.csv").open() as data:
        return {row["ex_date"]: float(row["value"]) for row in csv.DictReader(data)}[EX_DATE]


def Phi(x):
    return .5 * (1 + erf(x / sqrt(2)))


def black_scholes(S, K, tau, sigma, r, put=False):
    y = (log(S / K) + (r - sigma ** 2 / 2) * tau) / (sigma * sqrt(tau))
    call = S * Phi(y + sigma * sqrt(tau)) - K * exp(-r * tau) * Phi(y)
    return call - S + K * exp(-r * tau) if put else call


def trinomial_dividend(S0, K, tau, sigma, r, t_star, D, fixed=True, put=False, american=False, n=STEPS):
    """Trinomial tree a.) with one dividend at t_star, as a fixed amount (tree for S~ = S - D_t) or as a
    percentage of the share price (all nodes from t_star on multiplied by 1 - delta)."""
    dt_ = tau / n
    u = exp(sigma * sqrt(dt_ / 2))
    p = .5 + .5 * (r - sigma ** 2 / 2) * sqrt(dt_ / 2) / sigma
    p1, p2, p3 = p * p, 2 * p * (1 - p), (1 - p) ** 2
    i_star = ceil(t_star / dt_)
    delta = D / (S0 * exp(r * t_star))
    base = S0 - D * exp(-r * t_star) if fixed else S0

    def price(j):
        s = base * u ** (2 * np.arange(-j, j + 1))
        if fixed:
            return s + D * exp(-r * (t_star - j * dt_)) if j < i_star else s
        return s * (1 - delta) if j >= i_star else s

    def payoff(s):
        return np.maximum(K - s, 0.) if put else np.maximum(s - K, 0.)

    V = payoff(price(n))
    for j in range(n - 1, -1, -1):
        V = exp(-r * dt_) * (p1 * V[2:] + p2 * V[1:-1] + p3 * V[:-2])
        if american:
            V = np.maximum(V, payoff(price(j)))
    return float(V[0])


def main():
    close, adjusted = history("PFE.US.close"), history("PFE.US.adjusted")
    r = history("SVENY01")[START] / 100
    D = dividend()
    pre = [adjusted[d] for d in sorted(adjusted) if d <= START][-61:]
    if len(pre) != 61:
        raise ValueError("A full window of 60 daily log returns is required.")
    sigma = statistics.stdev(log(b / a) for a, b in zip(pre, pre[1:])) * sqrt(252)
    start, end, ex, cum = (dt.date.fromisoformat(d) for d in (START, END, EX_DATE, LAST_CUM))
    tau, t_star = (end - start).days / 365, (ex - start).days / 365
    S0, K = close[START], float(round(close[START]))
    D_t = D * exp(-r * t_star)

    table = {}
    for fixed in (True, False):
        for put in (False, True):
            for american in (False, True):
                table[(fixed, put, american)] = trinomial_dividend(S0, K, tau, sigma, r, t_star, D, fixed, put, american)
    rows = [["fixed amount" if f else "percentage", "put" if p else "call", "American" if a else "European", v]
            for (f, p, a), v in table.items()]
    with (OUTPUT / "SFEamerPfizer.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["dividend", "option", "style", "value_USD"])
        writer.writerows([row[:3] + [round(row[3], 4)] for row in rows])

    # Early exercise of the call on the last cum-dividend day: compare S - K with the call on S - D.
    tau_cum = (end - cum).days / 365

    def hold(S):
        return black_scholes(S - D, K, tau_cum, sigma, r)

    lo, hi = K, 2 * K
    while hi - lo > 1e-8:
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if mid - K >= hold(mid) else (mid, hi)
    s_crit = (lo + hi) / 2
    S_cum = close[LAST_CUM]

    c_am, p_am = table[(True, False, True)], table[(True, True, True)]
    return {"S0": S0, "K": K, "sigma": sigma, "r": r, "D": D, "D_t": D_t, "tau": tau, "t_star": t_star,
            "c_eur_fix": table[(True, False, False)], "c_am_fix": c_am,
            "p_eur_fix": table[(True, True, False)], "p_am_fix": p_am,
            "c_eur_pct": table[(False, False, False)], "c_am_pct": table[(False, False, True)],
            "p_eur_pct": table[(False, True, False)], "p_am_pct": table[(False, True, True)],
            "upper": p_am + S0 - K * exp(-r * tau), "lower": p_am + S0 - D_t - K,
            "s_crit": s_crit, "S_cum": S_cum, "hold_cum": hold(S_cum), "exercise_cum": S_cum - K,
            "tau_cum_days": (end - cum).days, "S_ex": close[EX_DATE], "S_end": close[END]}


if __name__ == "__main__":
    for key, value in main().items():
        print(f"{key:>14}: {value:.5f}")
