"""Discount factors, forward rates, FRA and swap rates from the US Treasury zero curve on 27 August 2026 (Table 10.1).

Zero yields: Gurkaynak-Sack-Wright (SVENY01-SVENY30, continuously compounded) on 27 August 2026; maturities that
are missing from the file would be interpolated linearly (none is missing). With V(t,T) = exp{-Y(t,T)(T-t)}:
  simple forward rate  F(t,T,T+1) = V(t,T)/V(t,T+1) - 1, equation (10.5);
  par swap rate        R_S(t,T) = {1 - V(t,T)} / sum_i V(t,t_i), annual fixed payments, equation (10.21);
  receiver swap with R_K = 4.5% and notional 1 (value per unit notional), equation (10.18).

Author: Daniel Traian Pele
"""
import csv
from math import exp
from pathlib import Path

OUTPUT = Path(__file__).resolve().parent
RK = .045


def main():
    with (OUTPUT / "observations.csv").open() as f:
        y = {int(r["series"][-2:]): float(r["value"]) / 100 for r in csv.DictReader(f)}
    known = sorted(m for m in y if m <= 10)
    Y = {}
    for m in range(1, 11):
        if m in y:
            Y[m] = y[m]
        else:
            lo, hi = max(k for k in known if k < m), min(k for k in known if k > m)
            Y[m] = y[lo] + (y[hi] - y[lo]) * (m - lo) / (hi - lo)
    V = {0: 1.}
    V.update({m: exp(-Y[m] * m) for m in Y})
    rows, annuity = [], 0.
    for m in range(1, 11):
        annuity += V[m]
        swap = (1 - V[m]) / annuity
        receiver = RK * annuity - 1 + V[m]
        rows.append({"T": m, "Y": Y[m], "V": V[m], "F": V[m - 1] / V[m] - 1, "swap": swap, "receiver": receiver})
    with (OUTPUT / "SFEswapCurve.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["maturity", "zero_yield", "discount_factor", "forward_rate_T-1_T", "par_swap_rate", "receiver_swap_4.5pct"])
        for r in rows:
            w.writerow([r["T"], round(r["Y"], 6), round(r["V"], 6), round(r["F"], 6), round(r["swap"], 6), round(r["receiver"], 6)])
    return rows


if __name__ == "__main__":
    for r in main():
        print({k: round(v, 5) for k, v in r.items()})
