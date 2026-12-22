"""Regenerate Chapter 8 from its independently runnable Quantlets and write chapter_values.tex."""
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
    tri = load_quantlet("SFEtriTree")["main"]()
    put = load_quantlet("SFEamerPut")["main"]()
    bnd = load_quantlet("SFEexerBoundary")["main"]()
    call = load_quantlet("SFEamerCall")["main"]()
    load_quantlet("SFEtrinomScheme")["main"]()
    path = load_quantlet("SFEamznPut")["main"]()
    pfe = load_quantlet("SFEamerPfizer")["main"]()
    eur = load_quantlet("SFEamerEuro")["main"]()

    # The textbook values of Tables 8.3 and 8.4 (8.2 and 8.3 in the fifth edition) are reproduced.
    assert round(tri["call_eur"], 3) == 30.769 and round(tri["call_am"], 3) == 30.769
    assert round(tri["put_eur"], 5) == 6.05140 and round(tri["put_am"], 5) == 6.21159
    # Approach a.) with n steps is the binomial model with 2n steps.
    assert abs(tri["call_eur"] - tri["binomial_100"]) < 1e-9
    assert abs(tri["explicit_500"] - tri["bs_call"]) < 1e-3
    # Theorem 8.1: without dividends the American call is the European call (Chapter 1 premium 23.62 USD).
    assert abs(put["c_am"] - put["c_eur_tree"]) < 1e-9 and abs(put["c_eur"] - 23.62) < .005
    assert abs(call["am_0.00"] - call["eurtree_0.00"]) < 1e-9 and call["am_0.05"] > call["eur_0.05"]
    assert abs(bnd["s_star_0"] - call["s_star"]) < 1e-6 and abs(bnd["s_star_end"] - bnd["limit"]) < 5
    assert abs(path["crit_start"] - put["s_crit"]) < 1e-6 and not path["exercised"]
    # For European options both dividend trees agree (Chapter 7); for the American call they do not.
    assert abs(pfe["c_eur_fix"] - pfe["c_eur_pct"]) < 1e-9 and abs(pfe["p_eur_fix"] - pfe["p_eur_pct"]) < 1e-9
    assert abs(round(pfe["c_eur_fix"], 2) - 1.16) < 1e-9 and pfe["c_am_pct"] > pfe["c_am_fix"] > pfe["c_eur_fix"]
    # Theorem 8.2: bounds for a discrete dividend and for continuous costs of carry with b < r.
    assert pfe["upper"] >= pfe["c_am_fix"] >= pfe["lower"]
    assert eur["upper"] >= eur["call_am"] >= eur["lower"] and eur["b"] < eur["r"]
    assert pfe["S_cum"] > pfe["s_crit"] and pfe["exercise_cum"] > pfe["hold_cum"]

    values = {
        "TriCall": number(tri["call_eur"], 3), "TriPutEur": number(tri["put_eur"], 5),
        "TriPutAm": number(tri["put_am"], 5), "TriExplicit": number(tri["explicit_50"], 3),
        "TriExplicitBig": number(tri["explicit_500"], 3), "TriBs": number(tri["bs_call"], 3),
        "AmznS": number(put["S0"]), "AmznK": number(put["K"], 0), "AmznVol": number(100 * put["sigma"]),
        "AmznR": number(100 * put["r"]), "AmznPutAm": number(put["p_am"]), "AmznPutEur": number(put["p_eur"]),
        "AmznPutEurTree": number(put["p_eur_tree"]), "AmznPremium": number(put["premium"]),
        "AmznPremiumPct": number(100 * put["premium"] / put["p_eur_tree"], 1),
        "AmznCrit": number(put["s_crit"]), "AmznCall": number(put["c_eur"]),
        "AmznCritLast": number(path["crit_last"]), "AmznCritLastDate": date(path["last_date"]),
        "AmznClosest": number(path["closest_close"]), "AmznClosestDate": date(path["closest_date"]),
        "AmznEnd": number(path["S_end"]), "AmznPayoff": number(path["payoff"]),
        "AmznPremiumMax": number(path["premium_max"]),
        "BndD": number(100 * bnd["d"], 0), "BndStart": number(bnd["s_star_0"], 1), "BndLimit": number(bnd["limit"], 0),
        "CallAm": number(call["am_0.05"]), "CallEur": number(call["eur_0.05"]), "CallNoDiv": number(call["eur_0.00"]),
        "PfeS": number(pfe["S0"]), "PfeK": number(pfe["K"], 0), "PfeVol": number(100 * pfe["sigma"]),
        "PfeD": number(pfe["D"]), "PfeDt": number(pfe["D_t"], 4),
        "PfeCallEur": number(pfe["c_eur_fix"]), "PfeCallAmFix": number(pfe["c_am_fix"]),
        "PfeCallAmPct": number(pfe["c_am_pct"]), "PfePutEur": number(pfe["p_eur_fix"]),
        "PfePutAm": number(pfe["p_am_fix"]), "PfeUpper": number(pfe["upper"]), "PfeLower": number(pfe["lower"]),
        "PfeCrit": number(pfe["s_crit"]), "PfeCum": number(pfe["S_cum"]), "PfeHold": number(pfe["hold_cum"]),
        "PfeExercise": number(pfe["exercise_cum"]), "PfeEx": number(pfe["S_ex"]), "PfeEnd": number(pfe["S_end"]),
        "PfeEndPayoff": number(max(pfe["S_end"] - pfe["K"], 0.)), "PfeRestDays": number(pfe["tau_cum_days"], 0),
        "EurS": number(eur["S0"], 5), "EurK": number(eur["K"]), "EurVol": number(100 * eur["sigma"]),
        "EurR": number(100 * eur["r"]), "EurD": number(100 * eur["d"]), "EurB": number(100 * eur["b"]),
        "EurCallEur": number(1e4 * eur["call_eur"], 1), "EurCallAm": number(1e4 * eur["call_am"], 1),
        "EurPutEur": number(1e4 * eur["put_eur"], 1), "EurPutAm": number(1e4 * eur["put_am"], 1),
        "EurPutPremiumPct": number(100 * (eur["put_am"] / eur["put_eur"] - 1), 1),
        "EurCritCall": number(eur["s_star"], 3), "EurCritPut": number(eur["s_star2"], 4),
        "EurUpper": number(1e4 * eur["upper"], 1), "EurLower": number(1e4 * eur["lower"], 1),
        "EurExDate": date(eur["exercise_date"]), "EurExClose": number(eur["exercise_close"], 4),
        "EurExCrit": number(eur["exercise_crit"], 4), "EurExValue": number(1e4 * eur["exercise_value"], 0),
        "EurExEuro": number(1e4 * eur["exercise_eur_put"], 0), "EurEnd": number(eur["S_end"], 4),
        "EurEndPayoff": number(1e4 * eur["payoff_end"], 0), "EurExDaysLeft": number(eur["exercise_days_left"], 0),
    }
    lines = [rf"\newcommand{{\ChEight{k}}}{{{v}}}" for k, v in values.items()]
    (ROOT / "chapter_values.tex").write_text("\n".join(lines) + "\n")
    return values


if __name__ == "__main__":
    for key, value in main().items():
        print(f"{key:>18}: {value}")
