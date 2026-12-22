"""Regenerate Chapter 2 from its six independently runnable QuantLets."""
import runpy
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def load_quantlet(name):
    return runpy.run_path(str(ROOT / name / (name + ".py")))


def number(value, digits=2):
    # Thin spaces group thousands, as elsewhere in the book.
    return f"{value:,.{digits}f}".replace(",", r"\,")


def main():
    cip = load_quantlet("SFEforwardCIP")
    fx = cip["main"]()
    parity_package = load_quantlet("SFEPutCall")
    parity = parity_package["main"]()
    exer = load_quantlet("SFEexerput")["main"]()
    optman = load_quantlet("SFEoptman")["main"]()
    binary = load_quantlet("SFEbinaryOnePeriod")["main"]()
    btc = load_quantlet("SFEbtcPutCall")["main"]()
    # The bitcoin options of Chapter 1 satisfy the parity with D_t = 0.
    assert abs(btc["call"] - btc["put"] - btc["forward_value"]) < 1e-8

    # Both insurance QuantLets solve the same strike equation for Amazon.
    assert abs(exer["amazon"]["strike"] - optman["strike"]) < 1e-8
    # The long forward is the difference of the call and put payoffs at expiry.
    assert abs(parity["forward_payoff"] - (parity["call_payoff"] - parity["put_payoff"])) < 1e-12
    # The one-period price lies above the Black-Scholes price for these inputs.
    assert binary["price"] > binary["black_scholes"]

    p = parity_package
    amazon, case_i, case_ii = exer["amazon"], exer["case_i"], exer["case_ii"]
    values = {
        "BtcSpotStart": number(btc["spot_start"], 0), "BtcSpotEnd": number(btc["spot_end"], 0),
        "BtcStrike": number(btc["strike"], 0), "BtcCall": number(btc["call"], 0), "BtcPut": number(btc["put"], 0),
        "BtcDiscStrike": number(btc["discounted_strike"], 0), "BtcForwardValue": number(btc["forward_value"], 0),
        "BtcForward": number(btc["forward_price"], 0), "BtcPutPayoff": number(btc["put_payoff"], 0),
        "SpotStart": number(p["S0"]), "SpotEnd": number(p["ST"]), "RatePct": number(100 * p["RATE"], 4),
        "HistVol": number(100 * p["SIGMA"]), "EurRatePct": number(100 * cip["R_EUR"], 4),
        "FXSpot": f"{cip['SPOT']:.5f}", "FXEnd": f"{cip['SPOT_END']:.5f}", "FXForward": f"{fx['forward']:.5f}",
        "FXValue": number(fx["value_notional"]), "FXValueAbs": number(abs(fx["value_notional"])),
        "CallCost": number(parity["call"]), "PutCost": number(parity["put"]),
        "ForwardValue": number(parity["forward_value"]), "DiscStrike": number(parity["discounted_strike"]),
        "AmznForward": number(parity["forward_price"]), "CallLow": number(parity["call_low"]),
        "CallHigh": number(parity["call_high"]), "PutLow": number(parity["put_low"]),
        "PutHigh": number(parity["put_high"]), "ButterflyCost": number(parity["butterfly_cost"]),
        "CallSpread": number(parity["call_spread"]), "SpreadBound": number(parity["spread_bound"]),
        "PutPayoff": number(parity["put_payoff"]), "ForwardPayoff": number(parity["forward_payoff"]),
        "InsStrike": number(amazon["strike"]), "InsShares": number(amazon["shares"]),
        "InsPut": number(amazon["put"]), "InsCall": number(amazon["call"]),
        "InsPutBudget": number(amazon["shares"] * amazon["put"]),
        "InsBond": number(amazon["bond"]), "InsCallBudget": number(amazon["call_budget"]),
        "PlainShares": number(optman["plain_shares"]), "UninsuredEnd": number(optman["uninsured_end"]),
        "InsuredEnd": number(optman["insured_end"]), "PutPayoffTotal": number(optman["put_payoff_total"]),
        "Crossover": number(optman["crossover"]),
        "BinUp": number(binary["S_up"]), "BinDown": number(binary["S_down"]), "BinCallUp": number(binary["C_up"]),
        "BinShares": number(binary["shares"], 4), "BinBondFace": number(binary["bond_face"]),
        "BinBondNow": number(binary["bond_now"]), "BinQ": number(binary["q"], 4),
        "BinPrice": number(binary["price"]), "BinReplica": number(binary["replica_at_close"]),
        "CaseiStrike": number(case_i["strike"]), "CaseiShares": number(case_i["shares"]),
        "CaseiOptions": number(case_i["options"]), "CaseiPut": number(case_i["put"]),
        "CaseiCall": number(case_i["call"]), "CaseiBond": number(case_i["bond"]),
        "CaseiCallBudget": number(case_i["call_budget"]), "CaseiiStrike": number(case_ii["strike"]),
        "CaseiiShares": number(case_ii["shares"]), "CaseiiPut": number(case_ii["put"]),
        "CaseiiCall": number(case_ii["call"]), "CaseiiBond": number(case_ii["bond"]),
    }
    lines = [r"\newcommand{\ChTwo" + key + "}{" + value + "}" for key, value in values.items()]
    (ROOT / "chapter_values.tex").write_text("\n".join(lines) + "\n")
    print("Reproduced six QuantLets and verified Chapter 2 arbitrage, insurance and binary-model identities.")


if __name__ == "__main__":
    main()
