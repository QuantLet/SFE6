"""Cox-Ross-Rubinstein trees for European calls without dividends and with a continuous dividend yield.

Table 7.1: the textbook call (S0 = 230, K = 210, tau = 0.5, sigma = 0.25, r = 0.04545, five steps).
Table 7.2: a call on one euro, priced in US dollars, from 27 August to 25 November 2026. The spot is the
EUR/USD close of 27 August 2026, the domestic rate is the one-year Treasury zero yield SVENY01 and the
foreign rate, which acts as a continuous dividend yield, is the one-year ECB AAA spot rate on that day.
The volatility is the annualised standard deviation of the 60 daily (Monday to Friday) log returns
before 27 August 2026.

Author: Daniel Traian Pele
"""
import csv
import datetime as dt
import statistics
from math import erf, exp, log, sqrt
from pathlib import Path

OUTPUT = Path(__file__).resolve().parent
START, END = "2026-08-27", "2026-11-25"


def history(series):
    with (OUTPUT / "observations.csv").open() as data:
        return {row["date"]: float(row["value"]) for row in csv.DictReader(data) if row["series"] == series}


def Phi(x):
    return .5 * (1 + erf(x / sqrt(2)))


def black_scholes_call(S, K, tau, sigma, r, b):
    y = (log(S / K) + (b - sigma ** 2 / 2) * tau) / (sigma * sqrt(tau))
    return exp((b - r) * tau) * S * Phi(y + sigma * sqrt(tau)) - exp(-r * tau) * K * Phi(y)


def crr_tree(S0, K, tau, sigma, r, b, n, call=True, exact_p=False):
    """Stock and option trees of (7.3)-(7.5); node (j, k) has k up moves after j steps.

    exact_p=True uses p = (exp(b dt) - d)/(u - d), which matches the mean of S_{j+1} instead of log S_{j+1}."""
    dt_ = tau / n
    u = exp(sigma * sqrt(dt_))
    p = (exp(b * dt_) - 1 / u) / (u - 1 / u) if exact_p else .5 + .5 * (b - sigma ** 2 / 2) * sqrt(dt_) / sigma
    stock = [[S0 * u ** (2 * k - j) for k in range(j + 1)] for j in range(n + 1)]
    sign = 1 if call else -1
    option = [None] * (n + 1)
    option[n] = [max(sign * (s - K), 0.) for s in stock[n]]
    for j in range(n - 1, -1, -1):
        option[j] = [exp(-r * dt_) * (p * option[j + 1][k + 1] + (1 - p) * option[j + 1][k]) for k in range(j + 1)]
    return {"u": u, "p": p, "dt": dt_, "stock": stock, "option": option}


def table_rows(tree, n, digits, opt_digits=3):
    """One row per price level S0*u^m, m = n, ..., -n, as in the printed tables."""
    rows = []
    for m in range(n, -n - 1, -1):
        level = tree["stock"][n][(m + n) // 2] if (m + n) % 2 == 0 else tree["stock"][n - 1][(m + n - 1) // 2]
        row = [round(level, digits)]
        for j in range(n + 1):
            if abs(m) <= j and (m + j) % 2 == 0:
                row.append(round(tree["option"][j][(m + j) // 2], opt_digits))
            else:
                row.append("")
        rows.append(row)
    return rows


def write(name, tree, n, tau, digits, opt_digits=3):
    with (OUTPUT / name).open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["stock_price"] + [f"t={j * tau / n:.4f}" for j in range(n + 1)])
        writer.writerows(table_rows(tree, n, digits, opt_digits))


def main():
    book = dict(S0=230., K=210., tau=.5, sigma=.25, r=.04545, b=.04545, n=5)
    t1 = crr_tree(**book)
    write("SFEbitreeCDiv_nodividend.csv", t1, 5, .5, 5)

    # The EODHD forex series also quotes weekends; keep Monday to Friday, as for the stock examples.
    fx = {d: v for d, v in history("EURUSD.FOREX").items() if dt.date.fromisoformat(d).weekday() < 5}
    r_usd = history("SVENY01")[START] / 100
    r_eur = history("ECB.AAA.SR_1Y")[START] / 100
    pre = [fx[d] for d in sorted(fx) if d <= START][-61:]
    if len(pre) != 61:
        raise ValueError("A full window of 60 daily log returns is required.")
    sigma = statistics.stdev(log(b / a) for a, b in zip(pre, pre[1:])) * sqrt(252)
    tau = (dt.date.fromisoformat(END) - dt.date.fromisoformat(START)).days / 365
    S0, K, n = fx[START], round(fx[START], 2), 6
    t2 = crr_tree(S0, K, tau, sigma, r_usd, r_usd - r_eur, n)
    write("SFEbitreeCDiv_eurusd.csv", t2, n, tau, 5, 4)
    exact = crr_tree(**book, exact_p=True)
    return {"book_V0": t1["option"][0][0], "book_V0_exact_p": exact["option"][0][0], "book_p_exact": exact["p"], "book_u": t1["u"], "book_p": t1["p"],
            "fx_S0": S0, "fx_ST": fx[END], "fx_K": K, "fx_tau": tau, "fx_sigma": sigma, "fx_rusd": r_usd,
            "fx_reur": r_eur, "fx_b": r_usd - r_eur, "fx_u": t2["u"], "fx_p": t2["p"], "fx_V0": t2["option"][0][0],
            "fx_bs": black_scholes_call(S0, K, tau, sigma, r_usd, r_usd - r_eur), "fx_n": n,
            "fx_rows": table_rows(t2, n, 5, 4), "book_rows": table_rows(t1, 5, 5)}


if __name__ == "__main__":
    for key, value in main().items():
        if not key.endswith("rows"):
            print(key, value)
