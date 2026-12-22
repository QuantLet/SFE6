"""Regenerate Chapter 7 from its independently runnable Quantlets and write chapter_values.tex."""
import datetime as dt
import runpy
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def load_quantlet(name):
    return runpy.run_path(str(ROOT / name / (name + ".py")))


def number(value, digits=2):
    # Thin spaces group thousands, as elsewhere in the book.
    return f"{value:,.{digits}f}".replace(",", r"\,")


def date(iso):
    d = dt.date.fromisoformat(iso)
    return f"{d.day} {d:%B %Y}"


def main():
    cdiv = load_quantlet("SFEbitreeCDiv")["main"]()
    conv = load_quantlet("SFEbinomConv")["main"]()
    pdiv = load_quantlet("SFEbitreePDiv")["main"]()
    fdiv = load_quantlet("SFEbitreeFDiv")["main"]()
    pfe = load_quantlet("SFEdivPfizer")["main"]()

    # The textbook numbers of Tables 7.1, 7.2 and 7.4 (same numbering in the fifth edition) are reproduced.
    assert abs(cdiv["book_V0"] - 30.378) < 5e-4 and abs(pdiv["V0"] - 28.384) < 5e-4
    assert [round(v, 3) for v in conv["book"]] == [30.378, 30.817, 30.724, 30.751, 30.769, 30.740]
    # The Chapter 1 premiums are the Black-Scholes limits of the trees.
    assert abs(conv["Amazon"]["bs"] - 23.62) < .005 and abs(conv["Bitcoin"]["bs"] - 6400) < .5
    assert conv["Amazon"]["odd_above"] and abs(conv["Amazon"]["err300"]) < .1
    # For a European call a known dividend only shifts the starting value: both dividend trees agree.
    assert abs(pfe["fixed"] - pfe["pct"]) < 1e-9 and abs(pfe["fixed"] - pfe["bs_fixed"]) < .005
    # The fixed-dividend tree starts from the random component S~_0 = S_0 - D_0.
    assert abs(fdiv["S0_tilde"] + fdiv["D"][0] - 230) < 1e-9

    a, b = conv["Amazon"], conv["Bitcoin"]
    values = {
        "FxSpot": number(cdiv["fx_S0"], 5), "FxEnd": number(cdiv["fx_ST"], 4), "FxK": number(cdiv["fx_K"], 2),
        "FxVol": number(100 * cdiv["fx_sigma"], 2), "FxRusd": number(100 * cdiv["fx_rusd"], 2),
        "FxReur": number(100 * cdiv["fx_reur"], 2), "FxCarry": number(100 * cdiv["fx_b"], 2),
        "FxTau": number(cdiv["fx_tau"], 4), "FxSteps": number(cdiv["fx_n"], 0), "FxU": number(cdiv["fx_u"], 5),
        "FxP": number(cdiv["fx_p"], 5), "FxCall": number(cdiv["fx_V0"], 4), "FxBs": number(cdiv["fx_bs"], 4),
        "BookExactP": number(cdiv["book_V0_exact_p"], 3), "BookPExact": number(cdiv["book_p_exact"], 5),
        "FxCallTenK": number(1e4 * cdiv["fx_V0"], 0),
        "AmznS": number(a["S0"]), "AmznK": number(a["K"], 0), "AmznVol": number(100 * a["sigma"]),
        "AmznBs": number(a["bs"]), "AmznFive": number(a["n5"]), "AmznFifty": number(a["n50"]),
        "AmznThreeHundred": number(a["n300"]), "AmznErrFive": number(a["err5"], 1),
        "AmznErrFifty": number(a["err50"], 2), "AmznErrThreeHundred": number(a["err300"], 2),
        "AmznEvenAbove": number(a["even_first_above"], 0),
        "BtcBs": number(b["bs"], 0), "BtcFive": number(b["n5"], 0), "BtcErrFive": number(b["err5"], 1),
        "BtcThreeHundred": number(b["n300"], 0), "BtcErrThreeHundred": number(b["err300"], 3),
        "BtcVol": number(100 * b["sigma"]),
        "FixCall": number(fdiv["V0"], 3), "FixStilde": number(fdiv["S0_tilde"], 2), "FixDzero": number(fdiv["D"][0], 2),
        "FixVThreeTwo": number(fdiv["V32"], 3), "FixSThreeTwo": number(fdiv["S32"], 2),
        "FixStildeThreeTwo": number(fdiv["S32_tilde"], 2), "FixDThree": number(fdiv["D"][3], 4),
        "PfeS": number(pfe["S0"]), "PfeK": number(pfe["K"], 0), "PfeVol": number(100 * pfe["sigma"]),
        "PfeNoDiv": number(pfe["no_div"]), "PfeFixed": number(pfe["fixed"]), "PfeDelta": number(100 * pfe["delta"]),
        "PfePv": number(pfe["pv"], 4), "PfeDrop": number(pfe["drop"]), "PfeBefore": number(pfe["close_before"]),
        "PfeBeforeDate": date(pfe["before_date"]), "PfeEx": number(pfe["close_ex"]), "PfeEnd": number(pfe["ST"]),
        "PfePayoff": number(pfe["payoff"]), "PfeGap": number(pfe["gap_max"]),
        "PfeGapPct": number(100 * (pfe["no_div"] / pfe["fixed"] - 1), 0),
    }
    with (ROOT / "chapter_values.tex").open("w") as out:
        for key, value in values.items():
            out.write(f"\\newcommand{{\\ChSeven{key}}}{{{value}}}\n")
    return values


if __name__ == "__main__":
    for k, v in main().items():
        print(k, v)
