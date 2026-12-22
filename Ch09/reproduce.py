"""Regenerate Chapter 9 from its independently runnable Quantlets and write chapter_values.tex."""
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
    comp = load_quantlet("SFEcompoundTree")["main"]()
    turbo = load_quantlet("SFEdaxTurbo")["main"]()
    dao = load_quantlet("SFEdownAndOut")["main"]()
    path = load_quantlet("SFEdaxPathDependent")["main"]()
    bask = load_quantlet("SFEbasketDAX")["main"]()

    # Tables 9.1-9.3 of the fifth edition are reproduced with r = 0.04545 (Table 7.1).
    assert round(comp["call0"], 2) == 38.91 and round(comp["compound0"], 2) == 22.49
    assert [round(x, 2) for x in comp["calls_T1"]] == [83.75, 32.30, 6.19]
    assert round(comp["compound_up"], 2) == 38.32 and round(comp["compound_down"], 2) == 6.25
    # The refined tree converges to the Geske (1979) formula.
    assert abs(comp["tree1000"] - comp["geske"]) < .01
    # Closed form of Section 9.3 against Monte Carlo with exact barrier crossing.
    for t in turbo["turbos"]:
        assert abs(t["price"] - t["mc"]) < 4 * t["mc_se"] and t["price"] < t["vanilla"]
    long5, long10, short5, short10 = turbo["turbos"]
    assert long5["knock_out"] == "2026-10-01" and long10["knock_out"] is None
    # Daily monitoring is worth more than continuous monitoring; the shifted barrier is close.
    assert dao["continuous"] < dao["daily_mc"] < dao["vanilla"]
    assert abs(dao["bgk"] - dao["daily_mc"]) < .1
    tab = {name: (v, se, pay) for name, v, se, pay in path["table"]}
    # The corrected lookback formula is the limit of the daily Monte Carlo values; the fifth edition's is too low.
    lb_c, lb_d = tab["Lookback put, continuous"][0], tab["Lookback put, daily"][0]
    assert lb_d < lb_c and path["lookback_old"] < lb_d
    assert tab["Fixed strike Asian call"][0] < tab["Plain vanilla call"][0] < tab["Chooser, T0 = 26 Oct"][0]
    assert bask["levy"] - bask["mc"] < 5 * bask["se"] + .05 and bask["mc"] < bask["upper"]

    c = .01
    values = {
        "CompR": "4.545", "CompCall": number(comp["call0"]), "CompTree": number(comp["compound0"]),
        "CompTreeFine": number(comp["tree1000"]), "CompGeske": number(comp["geske"]), "CompSstar": number(comp["s_star"]),
        "DaxS": number(turbo["S0"]), "DaxEnd": number(turbo["S_end"]), "DaxVol": number(100 * turbo["sigma"]),
        "DaxR": number(100 * turbo["r"]), "DaxDays": str(dao["monitoring_days"]),
        "TurboLongB": number(long5["B"], 0), "TurboLongP": number(long5["price"]), "TurboLongV": number(long5["vanilla"]),
        "TurboLongOut": date(long5["knock_out"]),
        "TurboLongTwoB": number(long10["B"], 0), "TurboLongTwoP": number(long10["price"]),
        "TurboLongTwoV": number(long10["vanilla"]), "TurboLongTwoPay": number(long10["payoff"]),
        "TurboShortB": number(short5["B"], 0), "TurboShortP": number(short5["price"]),
        "TurboShortV": number(short5["vanilla"]), "TurboShortPay": number(short5["payoff"]),
        "TurboShortTwoB": number(short10["B"], 0), "TurboShortTwoP": number(short10["price"]),
        "TurboShortTwoV": number(short10["vanilla"]), "TurboShortTwoPay": number(short10["payoff"]),
        "MonCont": number(dao["continuous"]), "MonDaily": number(dao["daily_mc"]), "MonDailySe": number(dao["daily_se"], 3),
        "MonBgk": number(dao["bgk"]), "MonShift": number(dao["shifted_barrier"], 0),
        "PathAvg": number(path["A_obs"]), "PathMax": number(path["M_obs"]),
        "ResetOne": number(path["reset_prices"][1]), "ResetTwo": number(path["reset_prices"][2]),
        "ChoiceCall": number(c * path["choice_call"]), "ChoicePut": number(c * path["choice_put"]),
        "LookOld": number(c * path["lookback_old"]),
    }
    keys = {"Plain vanilla call": "Vanilla", "Fixed strike Asian call": "Asian", "Average strike call": "AvgStrike",
            "Lookback put, continuous": "LookCont", "Lookback put, daily": "LookDaily",
            "Cliquet call, 3 resets": "Cliquet", "Chooser, T0 = 26 Oct": "Chooser"}
    for name, (v, se, pay) in tab.items():
        k = keys[name]
        values[k] = number(c * v)
        values[k + "Se"] = "" if se is None else (r"$<$0.001" if c * se < .0005 else number(c * se, 3))
        values[k + "Pay"] = "" if pay is None else number(c * pay)
    values.update({
        "BasketMc": number(bask["mc"]), "BasketSe": number(bask["se"], 3), "BasketLevy": number(bask["levy"]),
        "BasketUpper": number(bask["upper"]), "BasketVol": number(100 * bask["basket_vol"]), "BasketEnd": number(bask["B_T"]),
    })
    for i, n in enumerate(["Sap", "Sie", "Bas"]):
        values[f"Basket{n}S"] = number(bask["S0"][i])
        values[f"Basket{n}Vol"] = number(100 * bask["sigma"][i], 1)
        values[f"Basket{n}End"] = number(bask["S_T"][i])
    values["BasketCorrMin"] = number(bask["corr"][[0, 0, 1], [1, 2, 2]].min())
    values["BasketCorrMax"] = number(bask["corr"][[0, 0, 1], [1, 2, 2]].max())
    lines = ["% Generated by QuantLets/Ch09/reproduce.py. Do not edit by hand."]
    lines += [f"\\newcommand{{\\ChNine{k}}}{{{v}}}" for k, v in values.items()]
    (ROOT / "chapter_values.tex").write_text("\n".join(lines) + "\n")
    return values


if __name__ == "__main__":
    for k, v in main().items():
        print(f"ChNine{k} = {v}")
