"""Convergence of Cox-Ross-Rubinstein call prices to the Black-Scholes price.

Table 7.2: the textbook call (S0 = 230, K = 210, tau = 0.5, sigma = 0.25, r = 0.04545).
Figure 7.1 and the text: the two calls of Chapter 1, 27 August to 25 November 2026: the Amazon call (strike 255 USD)
and the bitcoin call (strike 80 000 USD). Volatilities are the annualised standard deviations of the 60
daily log returns before 27 August 2026 (252 trading days for Amazon, 365 calendar days for bitcoin);
the rate is the one-year Treasury zero yield SVENY01 on 27 August 2026.

Author: Daniel Traian Pele
"""
import csv
import datetime as dt
import statistics
from math import erf, exp, log, sqrt
from pathlib import Path

import numpy as np

OUTPUT = Path(__file__).resolve().parent
START, END = "2026-08-27", "2026-11-25"
BOOK_STEPS = (5, 10, 20, 50, 100, 150)


def history(series):
    with (OUTPUT / "observations.csv").open() as data:
        return {row["date"]: float(row["value"]) for row in csv.DictReader(data) if row["series"] == series}


def Phi(x):
    return .5 * (1 + erf(x / sqrt(2)))


def black_scholes_call(S, K, tau, sigma, r):
    y = (log(S / K) + (r - sigma ** 2 / 2) * tau) / (sigma * sqrt(tau))
    return S * Phi(y + sigma * sqrt(tau)) - exp(-r * tau) * K * Phi(y)


def crr_call(S, K, tau, sigma, r, n):
    """European call in the binomial model with the parameters (7.3)."""
    dt_ = tau / n
    u = exp(sigma * sqrt(dt_))
    p = .5 + .5 * (r - sigma ** 2 / 2) * sqrt(dt_) / sigma
    V = np.maximum(S * u ** (2 * np.arange(n + 1) - n) - K, 0.)
    for _ in range(n):
        V = exp(-r * dt_) * (p * V[1:] + (1 - p) * V[:-1])
    return float(V[0])


def volatility(prices, periods):
    pre = [prices[d] for d in sorted(prices) if d <= START][-61:]
    if len(pre) != 61:
        raise ValueError("A full window of 60 daily log returns is required.")
    return statistics.stdev(log(b / a) for a, b in zip(pre, pre[1:])) * sqrt(periods)


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})

    book = [crr_call(230, 210, .5, .25, .04545, n) for n in BOOK_STEPS]
    book_bs = black_scholes_call(230, 210, .5, .25, .04545)

    rate = history("SVENY01")[START] / 100
    tau = (dt.date.fromisoformat(END) - dt.date.fromisoformat(START)).days / 365
    amzn, btc = history("AMZN.US"), history("BTC-USD.CC")
    cases = {"Amazon": (amzn[START], 5 * round(amzn[START] / 5), volatility(amzn, 252)),
             "Bitcoin": (btc[START], 80000., volatility(btc, 365))}
    steps = np.arange(1, 301)
    rows, out = [], {}
    for name, (S0, K, sigma) in cases.items():
        bs = black_scholes_call(S0, K, tau, sigma, rate)
        prices = np.array([crr_call(S0, K, tau, sigma, rate, n) for n in steps])
        err = 100 * (prices / bs - 1)
        out[name] = {"S0": S0, "K": K, "sigma": sigma, "bs": bs, "prices": prices, "err": err}
    with (OUTPUT / "SFEbinomConv.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["steps", "amazon_crr_USD", "amazon_error_pct", "bitcoin_crr_USD", "bitcoin_error_pct"])
        for i, n in enumerate(steps):
            writer.writerow([n, round(out["Amazon"]["prices"][i], 4), round(out["Amazon"]["err"][i], 4),
                             round(out["Bitcoin"]["prices"][i], 2), round(out["Bitcoin"]["err"][i], 4)])
    with (OUTPUT / "SFEbinomConv_book.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["steps", "crr_call"])
        writer.writerows([[n, round(v, 3)] for n, v in zip(BOOK_STEPS, book)] + [["Black-Scholes", round(book_bs, 3)]])

    fig, ax = plt.subplots(figsize=(5.5, 2.95), layout="constrained")
    ax.spines[["top", "right"]].set_visible(False)
    amz = out["Amazon"]
    even, odd = steps % 2 == 0, steps % 2 == 1
    ax.plot(steps[even], amz["prices"][even], ".", ms=3, color="#0057D9", label="Binomial, even $n$")
    ax.plot(steps[odd], amz["prices"][odd], ".", ms=3, color="#E84A00", label="Binomial, odd $n$")
    ax.axhline(amz["bs"], color="black", lw=.8, ls="--", label=f"Black–Scholes {amz['bs']:.2f} USD")
    ax.set(xlabel="Number of time steps $n$", ylabel="Amazon call (USD)", xlim=(0, 300))
    ax.set_ylim(amz["bs"] - 1.2, amz["bs"] + 1.2)
    fig.legend(loc="outside lower center", ncols=3, frameon=False, fontsize=8)
    fig.savefig(OUTPUT / "SFEbinomConv.pdf", transparent=True, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(OUTPUT / "SFEbinomConv.png", dpi=180, transparent=True)
    plt.close(fig)

    summary = {"book": book, "book_bs": book_bs, "rate": rate, "tau": tau}
    for name, o in out.items():
        a = abs(o["err"])
        summary[name] = {"S0": o["S0"], "K": o["K"], "sigma": o["sigma"], "bs": o["bs"],
                         "n5": o["prices"][4], "n50": o["prices"][49], "n300": o["prices"][-1],
                         "err5": o["err"][4], "err50": o["err"][49], "err300": o["err"][-1],
                         "odd_above": bool((o["err"][0::2] > 0).all()),
                         "even_first_above": int(steps[1::2][np.argmax(o["err"][1::2] > 0)]),
                         "first_below_01": int(steps[np.argmax(np.array([a[i:].max() for i in range(len(a))]) < .1)])}
    return summary


if __name__ == "__main__":
    for key, value in main().items():
        print(key, value)
