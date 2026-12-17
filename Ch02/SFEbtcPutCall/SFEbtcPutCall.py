"""Put-call parity and the forward price for the 90-day bitcoin options of Chapter 1.

Author: Daniel Traian Pele
"""
import csv
import datetime as dt
import math
import statistics
from math import exp, log, sqrt
from pathlib import Path
from statistics import NormalDist

OUTPUT = Path(__file__).resolve().parent
START, END = "2026-08-27", "2026-11-25"


def history(series):
    with (OUTPUT / "observations.csv").open() as data:
        return {row["date"]: float(row["value"]) for row in csv.DictReader(data)
                if row["series"] == series}


def write_csv(name, header, values):
    with (OUTPUT / (name + ".csv")).open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(header)
        writer.writerows(values)


BTC = history("BTC-USD.CC")
S0, ST = BTC[START], BTC[END]
RATE = history("SVENY01")[START] / 100
T = (dt.date.fromisoformat(END) - dt.date.fromisoformat(START)).days / 365
# Bitcoin trades every calendar day: 60 daily log returns, annualized with 365 days (Chapter 1).
pretrade = [BTC[day] for day in sorted(BTC) if day <= START][-61:]
SIGMA = statistics.stdev(math.log(b / a) for a, b in zip(pretrade, pretrade[1:])) * math.sqrt(365)
K = 1000 * round(S0 / 1000)


def premium(kind):
    normal = NormalDist()
    d1 = (log(S0 / K) + (RATE + .5 * SIGMA**2) * T) / (SIGMA * sqrt(T))
    d2 = d1 - SIGMA * sqrt(T)
    if kind == "call":
        return S0 * normal.cdf(d1) - K * exp(-RATE * T) * normal.cdf(d2)
    return K * exp(-RATE * T) * normal.cdf(-d2) - S0 * normal.cdf(-d1)


def main():
    call, put = premium("call"), premium("put")
    disc_strike = K * exp(-RATE * T)
    forward_value = S0 - disc_strike          # Theorem 2.3 with D_t = 0: bitcoin pays no dividends
    assert abs((call - put) - forward_value) < 1e-8
    summary = {"spot_start": S0, "spot_end": ST, "strike": K, "rate": RATE, "sigma": SIGMA,
               "call": call, "put": put, "discounted_strike": disc_strike, "forward_value": forward_value,
               "forward_price": S0 * exp(RATE * T), "call_payoff": max(ST - K, 0), "put_payoff": max(K - ST, 0),
               "forward_payoff": ST - K}
    write_csv("SFEbtcPutCall_summary", list(summary), [list(summary.values())])
    return summary


if __name__ == "__main__":
    print(main())
