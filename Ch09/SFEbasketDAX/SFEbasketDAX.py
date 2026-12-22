"""Basket call on SAP, Siemens and BASF, 27 August to 25 November 2026 (Table 9.6).

The basket holds shares worth 100/3 EUR of each stock at the close of 27 August 2026, so B0 = 100 EUR, and the
call is at the money, K = 100. None of the three stocks goes ex-dividend in the period, so b = r (one-year ECB AAA
rate). Volatilities and correlations come from the 60 daily log returns before the start (XETRA closes, EODHD).
Three prices are compared:
  * Monte Carlo of the three-dimensional geometric Brownian motion (1 000 000 draws of S_T, seed 2026);
  * the lognormal approximation of Levy (1992), which matches the first two moments of B_T;
  * the sum of the three single-stock calls, an upper bound because max(., 0) is convex.

Author: Daniel Traian Pele
"""
import csv
import datetime as dt
import statistics
from math import erf, exp, log, sqrt
from pathlib import Path

import numpy as np

OUTPUT = Path(__file__).resolve().parent
SEED = 2026

START, END = "2026-08-27", "2026-11-25"


def history(series):
    with (OUTPUT / "observations.csv").open() as data:
        return {row["date"]: float(row["value"]) for row in csv.DictReader(data) if row["series"] == series}


def Phi(x):
    return .5 * (1 + erf(x / sqrt(2)))


def black_scholes(S, K, tau, sigma, r, put=False):
    """European call or put without dividends (b = r)."""
    if tau <= 0:
        return max(K - S, 0.) if put else max(S - K, 0.)
    d1 = (log(S / K) + (r + sigma ** 2 / 2) * tau) / (sigma * sqrt(tau))
    d2 = d1 - sigma * sqrt(tau)
    call = S * Phi(d1) - K * exp(-r * tau) * Phi(d2)
    return call - S + K * exp(-r * tau) if put else call


def volatility(prices, periods=252):
    """Annualised standard deviation of the 60 daily log returns before START."""
    pre = [prices[d] for d in sorted(prices) if d <= START][-61:]
    if len(pre) != 61:
        raise ValueError("A full window of 60 daily log returns is required.")
    return statistics.stdev(log(b / a) for a, b in zip(pre, pre[1:])) * sqrt(periods)


def year_fraction(a, b):
    return (dt.date.fromisoformat(b) - dt.date.fromisoformat(a)).days / 365


def dax_inputs():
    """DAX (performance index, dividends reinvested, so b = r) and the euro rate on 27 August 2026."""
    dax = history("GDAXI.INDX")
    return dax, volatility(dax), history("ECB.AAA.SR_1Y")[START] / 100, year_fraction(START, END)


def style(plt):
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})


def save(fig, name):
    fig.savefig(OUTPUT / f"{name}.pdf", transparent=True, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(OUTPUT / f"{name}.png", dpi=180, transparent=True)

STOCKS = ["SAP.XETRA", "SIE.XETRA", "BAS.XETRA"]
NAMES = ["SAP", "Siemens", "BASF"]


def main():
    prices = {s: history(s) for s in STOCKS}
    r = history("ECB.AAA.SR_1Y")[START] / 100
    tau = year_fraction(START, END)
    pre = [d for d in sorted(prices[STOCKS[0]]) if d <= START][-61:]
    returns = np.array([[log(prices[s][b] / prices[s][a]) for a, b in zip(pre, pre[1:])] for s in STOCKS])
    sig = returns.std(axis=1, ddof=1) * sqrt(252)
    corr = np.corrcoef(returns)
    S0 = np.array([prices[s][START] for s in STOCKS])
    w = 100 / 3 / S0
    K = 100.

    cov = np.outer(sig, sig) * corr * tau
    rng = np.random.default_rng(SEED)
    z = rng.multivariate_normal(np.zeros(3), cov, size=1_000_000)
    ST = S0 * np.exp((r - sig ** 2 / 2) * tau + z)
    pay = exp(-r * tau) * np.maximum(ST @ w - K, 0)
    mc, se = float(pay.mean()), float(pay.std() / sqrt(len(pay)))

    a = w * S0 * exp(r * tau)
    m1 = a.sum()
    m2 = float(a @ np.exp(cov) @ a)
    v = log(m2 / m1 ** 2)
    d1 = (log(m1 / K) + v / 2) / sqrt(v)
    levy = exp(-r * tau) * (m1 * Phi(d1) - K * Phi(d1 - sqrt(v)))
    singles = [black_scholes(100 / 3, 100 / 3, tau, s, r) for s in sig]
    upper = sum(singles)
    basket_vol = sqrt(v / tau)

    end = np.array([prices[s][END] for s in STOCKS])
    B_T = float(end @ w)
    with (OUTPUT / "SFEbasketDAX.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["stock", "S0", "S_T", "shares_in_basket", "volatility", "corr_SAP", "corr_Siemens", "corr_BASF"])
        for i, n in enumerate(NAMES):
            writer.writerow([n, S0[i], end[i], round(w[i], 6), round(sig[i], 6), *np.round(corr[i], 4)])
        writer.writerow([])
        writer.writerow(["quantity", "value"])
        for k, v_ in [("monte_carlo", mc), ("mc_std_error", se), ("levy", levy), ("sum_of_single_calls", upper),
                      ("basket_volatility", basket_vol), ("B_T", B_T), ("payoff", max(B_T - K, 0))]:
            writer.writerow([k, round(v_, 6)])
    return {"S0": S0, "S_T": end, "w": w, "sigma": sig, "corr": corr, "r": r, "tau": tau, "mc": mc, "se": se,
            "levy": levy, "singles": singles, "upper": upper, "basket_vol": basket_vol, "B_T": B_T}


if __name__ == "__main__":
    for k, v in main().items():
        print(f"{k:>10}: {v}")
