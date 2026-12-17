"""Regenerate Chapter 1 from its five independently runnable QuantLets."""
import csv
import math
import runpy
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
STRATEGIES = ('SFEshortCall', 'SFSbottomstraddle')


def load_quantlet(name):
    return runpy.run_path(str(ROOT / name / (name + ".py")))


def main():
    fx = load_quantlet("SFEforwardFX")
    fx_gain = fx["main"]()
    close = fx["closeout"]()
    btc = load_quantlet("SFEbtcStraddle")["main"]()
    terminal = load_quantlet("SFEcompounding")["main"]()
    strategies = {name: load_quantlet(name) for name in STRATEGIES}
    short = strategies["SFEshortCall"]
    s0, st = short["S0"], short["ST"]
    low, k, high = short["LOW"], short["K"], short["HIGH"]
    growth, rate = short["GROWTH"], short["RATE"]
    call, put = short["premium"]("call", k), short["premium"]("put", k)
    np.testing.assert_allclose(call - put, s0 - k / growth, atol=1e-10)

    # Check each contract at its kinks, both tails and the observed closing price.
    x = np.array([0, low, k, high, 2*k, st])
    expected = {
        "SFEshortCall": -np.maximum(x-k, 0),
        "SFSbottomstraddle": abs(x-k),
    }
    results = {}
    for name, package in strategies.items():
        legs = package["LEGS"]
        payoff, profit, cost = package["calculate"](legs, x)
        np.testing.assert_allclose(payoff, expected[name], atol=1e-12)
        np.testing.assert_allclose(profit, expected[name] - cost*growth, atol=1e-12)
        results[name] = package["run"](name, legs)

    with (ROOT / "strategy_answers.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["quantlet", "initial_cost_USD", "terminal_payoff_USD", "terminal_profit_USD"])
        for name, result in results.items():
            writer.writerow([name, result["initial_cost"], result["terminal_payoff"], result["terminal_profit"]])

    straddle = results["SFSbottomstraddle"]
    values = {"SpotStart": s0, "SpotEnd": st, "HistVol": short["SIGMA"]*100, "RatePct": rate*100,
              "AnnualPct": 100*math.expm1(rate), "EquivalentEnd": terminal, "AnnualSame": 1000*(1+rate),
              "CallCost": call, "PutCost": put, "CallCarried": growth*call, "BreakEvenCall": k+growth*call,
              "StraddleDebit": straddle["initial_cost"]*growth, "StraddleProfit": straddle["terminal_profit"],
              "StraddlePayoff": straddle["terminal_payoff"], "FXLoss": abs(float(fx_gain)),
              "ShortSharesGain": 1000*(s0-st),
              "CloseSpot": close["spot"], "CloseRusd": 100*close["r_usd"], "CloseReur": 100*close["r_eur"],
              "CloseDays": close["days"], "CloseFwd": close["forward"], "CloseUpfront": close["upfront"],
              "CloseLocked": -close["locked"],
              "BtcSpotStart": btc["spot_start"], "BtcSpotEnd": btc["spot_end"], "BtcStrike": btc["strike"],
              "BtcVol": 100*btc["sigma"], "BtcCall": btc["call"], "BtcPut": btc["put"],
              "BtcDebit": btc["debit_at_expiry"], "BtcLower": btc["lower"], "BtcUpper": btc["upper"],
              "BtcMovePct": btc["move_pct"], "BtcPayoff": btc["payoff"], "BtcProfit": btc["profit"],
              "AmznMovePct": 100*straddle["initial_cost"]*growth/k}
    values["StraddleLower"] = k - values["StraddleDebit"]
    values["StraddleUpper"] = k + values["StraddleDebit"]
    for suffix, strike in (("Low", low), ("High", high)):
        values["Call" + suffix] = short["premium"]("call", strike)
        values["Put" + suffix] = short["premium"]("put", strike)
    lines = []
    for key, value in values.items():
        digits = {"RatePct": 4, "AnnualPct": 4, "CloseRusd": 4, "CloseReur": 4, "CloseSpot": 4,
                  "CloseFwd": 5, "CloseDays": 0}.get(key, 2)
        text = f"{value:,.0f}".replace(",", r"\,") if key in ("CloseUpfront", "CloseLocked") or (key.startswith("Btc") and key not in ("BtcVol", "BtcMovePct")) else f"{value:.{digits}f}"
        lines.append(r"\newcommand{\Ch" + key + "}{" + text + "}")
    (ROOT / "chapter_values.tex").write_text("\n".join(lines) + "\n")
    print("Reproduced five QuantLets and verified Chapter 1 payoff and compounding identities.")


if __name__ == "__main__":
    main()
